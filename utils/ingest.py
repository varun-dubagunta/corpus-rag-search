"""
Document Ingestion
------------------
Handles two input modes:
  1. arXiv IDs from a text file  → downloads PDFs via arXiv API
  2. Local PDF folder            → reads whatever PDFs are already there

Output: list of Document objects with text + metadata (title, source, page)
"""

import os
import time
import arxiv
import fitz   # PyMuPDF
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Document:
    """A single chunk-ready document with text and provenance metadata."""
    text:    str
    source:  str                      # filename or arXiv ID
    title:   str  = ''
    authors: str  = ''
    page:    int  = 0
    meta:    dict = field(default_factory=dict)


def load_pdf(pdf_path: str, source_label: Optional[str] = None) -> List[Document]:
    """Extract text page-by-page from a PDF file."""
    docs = []
    label = source_label or Path(pdf_path).stem

    try:
        pdf = fitz.open(pdf_path)
        for page_num, page in enumerate(pdf):
            text = page.get_text().strip()
            if len(text) < 50:        # skip near-empty pages (figures, etc.)
                continue
            docs.append(Document(
                text=text,
                source=label,
                page=page_num + 1,
            ))
        pdf.close()
    except Exception as e:
        print(f"  [warn] Could not read {pdf_path}: {e}")

    return docs


def load_from_pdf_dir(pdf_dir: str) -> List[Document]:
    """Load all PDFs from a directory."""
    pdf_dir = Path(pdf_dir)
    pdfs = list(pdf_dir.glob('*.pdf'))

    if not pdfs:
        print(f"  [info] No PDFs found in {pdf_dir}")
        return []

    print(f"Loading {len(pdfs)} PDFs from {pdf_dir}...")
    docs = []
    for pdf_path in pdfs:
        print(f"  → {pdf_path.name}")
        pages = load_pdf(str(pdf_path))
        docs.extend(pages)

    print(f"  Loaded {len(docs)} pages from local PDFs")
    return docs


def load_from_arxiv_ids(ids_file: str, pdf_dir: str) -> List[Document]:
    """
    Download PDFs for arXiv IDs listed in a text file (one per line).
    Skips IDs that have already been downloaded.
    """
    ids_file = Path(ids_file)
    if not ids_file.exists():
        print(f"  [info] No arXiv IDs file found at {ids_file}")
        return []

    pdf_dir = Path(pdf_dir)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    with open(ids_file) as f:
        ids = [line.strip() for line in f if line.strip() and not line.startswith('#')]

    if not ids:
        return []

    print(f"Processing {len(ids)} arXiv IDs...")
    docs = []
    client = arxiv.Client()

    for arxiv_id in ids:
        pdf_path = pdf_dir / f"{arxiv_id.replace('/', '_')}.pdf"

        # Download only if not already cached
        if not pdf_path.exists():
            try:
                print(f"  ↓ Downloading {arxiv_id}...")
                search = arxiv.Search(id_list=[arxiv_id])
                paper  = next(client.results(search))
                paper.download_pdf(dirpath=str(pdf_dir),
                                   filename=pdf_path.name)
                time.sleep(1)   # be polite to arXiv API
            except Exception as e:
                print(f"  [warn] Could not download {arxiv_id}: {e}")
                continue
        else:
            print(f"  ✓ {arxiv_id} already cached")
            # Fetch metadata without downloading
            try:
                search = arxiv.Search(id_list=[arxiv_id])
                paper  = next(client.results(search))
            except Exception:
                paper = None

        pages = load_pdf(str(pdf_path), source_label=arxiv_id)

        # Attach metadata if available
        if 'paper' in dir() and paper:
            for doc in pages:
                doc.title   = paper.title
                doc.authors = ', '.join(a.name for a in paper.authors[:3])
                doc.meta    = {'arxiv_id': arxiv_id, 'url': paper.entry_id}

        docs.extend(pages)

    print(f"  Loaded {len(docs)} pages from arXiv papers")
    return docs


def load_all(config: dict) -> List[Document]:
    """
    Entry point — loads from both sources and deduplicates.
    Pass the full config dict (loaded from config.yaml).
    """
    paths = config['paths']
    docs  = []

    # arXiv
    arxiv_docs = load_from_arxiv_ids(
        ids_file=paths['arxiv_ids_file'],
        pdf_dir=paths['pdf_dir']
    )
    docs.extend(arxiv_docs)

    # Local PDFs (skip ones already downloaded from arXiv)
    local_docs = load_from_pdf_dir(paths['pdf_dir'])

    # Deduplicate by source label — don't double-count arXiv downloads
    arxiv_sources = {d.source for d in arxiv_docs}
    local_docs = [d for d in local_docs
                  if d.source not in arxiv_sources]
    docs.extend(local_docs)

    print(f"\nTotal pages loaded: {len(docs)}")
    return docs
