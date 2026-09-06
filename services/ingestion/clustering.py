"""soft clustering of embeddings for raptor: gmm with k picked by bic"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

try:
    import umap  # type: ignore

    REDUCER = "umap"
except ImportError:
    umap = None
    REDUCER = "pca"

# Posterior above which a node joins a cluster. The paper's value.
PROBABILITY_THRESHOLD = 0.10
MAX_COMPONENTS = 12
MIN_NODES_TO_CLUSTER = 4
SEED = 0


def _reduce(vectors: np.ndarray, target_dim: int, n_neighbors: int) -> np.ndarray:
    """a gmm over raw 2560-d vectors is degenerate, so project first (umap or pca)"""
    n_samples, n_features = vectors.shape
    dim = max(2, min(target_dim, n_samples - 2, n_features))
    if n_samples <= dim + 1:
        return vectors

    if REDUCER == "umap" and umap is not None:
        return umap.UMAP(
            n_neighbors=min(n_neighbors, n_samples - 1),
            n_components=dim,
            metric="cosine",
            random_state=SEED,
        ).fit_transform(vectors)

    return PCA(n_components=dim, random_state=SEED).fit_transform(vectors)


def _best_component_count(vectors: np.ndarray) -> int:
    """Number of components by BIC, so the corpus picks k rather than a constant."""
    ceiling = min(MAX_COMPONENTS, len(vectors) - 1)
    if ceiling < 2:
        return 1

    scores: list[tuple[float, int]] = []
    for k in range(1, ceiling + 1):
        try:
            model = GaussianMixture(n_components=k, random_state=SEED)
            model.fit(vectors)
            scores.append((model.bic(vectors), k))
        except (ValueError, np.linalg.LinAlgError):
            break  # singular at this k; larger k is only worse
    return min(scores)[1] if scores else 1


def _soft_assign(vectors: np.ndarray) -> list[list[int]]:
    k = _best_component_count(vectors)
    if k <= 1:
        return [list(range(len(vectors)))]

    model = GaussianMixture(n_components=k, random_state=SEED)
    model.fit(vectors)
    probabilities = model.predict_proba(vectors)

    clusters: list[list[int]] = [[] for _ in range(k)]
    for i, row in enumerate(probabilities):
        joined = [c for c in range(k) if row[c] >= PROBABILITY_THRESHOLD]
        # a vector that clears no threshold goes to its most likely cluster
        for c in joined or [int(np.argmax(row))]:
            clusters[c].append(i)
    return [c for c in clusters if c]


def cluster(embeddings: list[list[float]]) -> list[list[int]]:
    """member indices per cluster, clusters may overlap"""
    vectors = np.asarray(embeddings, dtype=np.float32)
    if len(vectors) < MIN_NODES_TO_CLUSTER:
        return [list(range(len(vectors)))]

    out: list[list[int]] = []
    for members in _soft_assign(_reduce(vectors, target_dim=10, n_neighbors=15)):
        if len(members) < MIN_NODES_TO_CLUSTER * 2:
            out.append(members)
            continue
        local = _reduce(vectors[members], target_dim=5, n_neighbors=10)
        out.extend([members[i] for i in group] for group in _soft_assign(local))

    # global and local clustering can agree, dedupe so members aren't summarised twice
    seen: set[tuple[int, ...]] = set()
    unique: list[list[int]] = []
    for members in out:
        key = tuple(sorted(members))
        if key not in seen:
            seen.add(key)
            unique.append(sorted(members))
    return unique
