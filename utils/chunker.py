"""
Text Chunking
-------------
Splits raw page-level Document objects into smaller overlapping chunks
suitable for embedding and retrieval.

Chunk size and overlap are controlled by config.yaml.
"""

from typing import List
from utils.ingest import Document


def chunk_documents(docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    """
    Split each document's text into overlapping word-based chunks.
    Preserves source metadata (title, source, page) on every chunk.

    Args:
        docs:          list of page-level Document objects
        chunk_size:    target chunk size in words
        chunk_overlap: overlap in words between adjacent chunks

    Returns:
        list of chunk-level Document objects
    """
    chunks = []

    for doc in docs:
        words = doc.text.split()

        if len(words) <= chunk_size:
            # Page is short enough — keep as one chunk
            chunks.append(Document(
                text=doc.text,
                source=doc.source,
                title=doc.title,
                authors=doc.authors,
                page=doc.page,
                meta={**doc.meta, 'chunk_idx': 0}
            ))
            continue

        step  = chunk_size - chunk_overlap
        start = 0
        idx   = 0

        while start < len(words):
            end        = min(start + chunk_size, len(words))
            chunk_text = ' '.join(words[start:end])

            chunks.append(Document(
                text=chunk_text,
                source=doc.source,
                title=doc.title,
                authors=doc.authors,
                page=doc.page,
                meta={**doc.meta, 'chunk_idx': idx}
            ))

            if end == len(words):
                break

            start += step
            idx   += 1

    print(f"Chunked {len(docs)} pages → {len(chunks)} chunks "
          f"(size={chunk_size}, overlap={chunk_overlap})")
    return chunks
