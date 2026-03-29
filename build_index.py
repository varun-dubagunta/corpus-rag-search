"""
Build Index
-----------
Run this ONCE to ingest your corpus and build the vector store.
After this, query.py loads the index from disk instantly.

Usage:
    python build_index.py                        # uses config.yaml defaults
    python build_index.py --config config.yaml   # explicit config path
    python build_index.py --rebuild              # force rebuild even if index exists
"""

import argparse
import yaml
from utils.ingest import load_all
from utils.chunker import chunk_documents
from utils.vectorstore import VectorStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',  type=str, default='config.yaml')
    parser.add_argument('--rebuild', action='store_true',
                        help='Force rebuild even if index already exists')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    store = VectorStore(config)

    if store.is_built() and not args.rebuild:
        print("Index already exists. Use --rebuild to force rebuild.")
        print(f"Index location: {config['paths']['vectorstore_dir']}")
        return

    # Load documents from both sources
    docs = load_all(config)

    if not docs:
        print("\nNo documents loaded. Make sure you have either:")
        print(f"  • PDFs in:          {config['paths']['pdf_dir']}")
        print(f"  • arXiv IDs in:     {config['paths']['arxiv_ids_file']}")
        return

    # Chunk
    chunks = chunk_documents(
        docs,
        chunk_size=config['chunking']['chunk_size'],
        chunk_overlap=config['chunking']['chunk_overlap']
    )

    # Build and save vector store
    store.build(chunks)
    print("\nDone. Run python query.py to start querying.")


if __name__ == '__main__':
    main()
