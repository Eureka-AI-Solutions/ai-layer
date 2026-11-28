import zlib
from collections import Counter

import bm25s
import Stemmer
from llama_index.core.schema import MetadataMode, TextNode
from qdrant_client import AsyncQdrantClient, models

import config as _cfg

COLLECTION = "user_docs"
VECTOR_NAME = "bm25"
BATCH = 256

SPARSE_CONFIG = {VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)}

_stemmer = Stemmer.Stemmer("english")


def bm25_text(text: str, metadata: dict) -> str:
    return TextNode(text=text, metadata=metadata).get_content(metadata_mode=MetadataMode.EMBED)


def tokenize(texts: list[str]) -> list[list[str]]:
    if not texts:
        return []
    tokens = bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer, return_ids=False, show_progress=False)
    # return_ids=False gives plain token lists, the declared union also allows Tokenized
    assert isinstance(tokens, list)
    return tokens


def token_index(token: str) -> int:
    return zlib.crc32(token.encode("utf-8"))


def _counts(tokens: list[str]) -> dict[int, int]:
    out: dict[int, int] = {}
    for token, n in Counter(tokens).items():
        idx = token_index(token)
        out[idx] = out.get(idx, 0) + n
    return out


def doc_vector(tokens: list[str]) -> models.SparseVector | None:
    if not tokens:
        return None
    dl = len(tokens)
    norm = _cfg.BM25_K1 * (1 - _cfg.BM25_B + _cfg.BM25_B * dl / _cfg.BM25_AVG_LEN)
    # idf is applied by qdrant, colliding tokens sum their weights
    values: dict[int, float] = {}
    for token, tf in Counter(tokens).items():
        idx = token_index(token)
        values[idx] = values.get(idx, 0.0) + tf / (tf + norm)
    return models.SparseVector(indices=list(values), values=list(values.values()))


def query_vector(tokens: list[str]) -> models.SparseVector | None:
    if not tokens:
        return None
    counts = _counts(tokens)
    return models.SparseVector(indices=list(counts), values=[float(v) for v in counts.values()])


def _doc_filter(document_ids: list[str]) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="id", match=models.MatchAny(any=document_ids))])


async def add_vectors(aclient: AsyncQdrantClient, items: list[tuple[str, str]]) -> int:
    """items are (point id, bm25 text), the dense vector is left untouched"""
    done = 0
    for i in range(0, len(items), BATCH):
        chunk = items[i:i + BATCH]
        all_tokens = tokenize([text for _, text in chunk])
        points = []
        for (point_id, _), tokens in zip(chunk, all_tokens):
            vec = doc_vector(tokens)
            if vec is not None:
                points.append(models.PointVectors(id=point_id, vector={VECTOR_NAME: vec}))
        if points:
            await aclient.update_vectors(collection_name=COLLECTION, points=points)
            done += len(points)
    return done


async def upsert_nodes(aclient: AsyncQdrantClient, nodes: list) -> int:
    items = [(n.node_id, bm25_text(n.text, n.metadata)) for n in nodes]
    return await add_vectors(aclient, items)


async def search(aclient: AsyncQdrantClient, question: str, document_ids: list[str], limit: int) -> list:
    vec = query_vector((tokenize([question]) or [[]])[0])
    if vec is None:
        return []
    res = await aclient.query_points(
        collection_name=COLLECTION,
        query=vec,
        using=VECTOR_NAME,
        query_filter=_doc_filter(document_ids),
        limit=limit,
        with_payload=True,
    )
    return res.points

