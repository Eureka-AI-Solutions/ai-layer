"""rebuild the hierarchy and/or raptor tree from existing chunks without re-embedding"""
import argparse
import asyncio
import sys

import config
from handlers.document_handler import DocumentHandler
from services.retrieval.searcher import DocumentSearcher


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("document_id")
    parser.add_argument("--structural", action="store_true")
    parser.add_argument("--raptor", action="store_true")
    args = parser.parse_args()
    both = not (args.structural or args.raptor)

    handler = DocumentHandler()
    searcher = DocumentSearcher(index=handler.index, vector_store=handler.vector_store, qdrant_client=handler.qdrant_client)
    nodes = await searcher.fetch_all_nodes([args.document_id])
    if not nodes:
        print(f"no chunks found for {args.document_id}")
        return 1
    nodes.sort(key=lambda n: n.metadata.get("start_char") or 0)
    name = nodes[0].metadata.get("name", args.document_id)
    print(f"{name}: {len(nodes)} chunks")

    if (both or args.structural) and config.HIERARCHY_MODE in ("structural", "both"):
        print(await handler.hierarchy_builder.build(args.document_id, name, nodes))
    if (both or args.raptor) and handler.raptor_builder is not None:
        print(await handler.raptor_builder.build(args.document_id, name, nodes))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
