# RAG Pipeline for Scientific Literature

A corpus-agnostic retrieval-augmented generation system for querying research 
papers in natural language, combining hybrid dense and sparse retrieval with 
local LLM inference.

## Background

Active research in high energy physics requires constant engagement with a 
large and growing body of literature — CMS publications, phenomenology papers, 
detector performance studies, and analysis notes that span decades of work at 
the LHC. Finding relevant methodology or results across that corpus is 
time-consuming, and general-purpose search tools have no awareness of the 
specific terminology or context that makes a paper relevant to a given analysis.

This project builds a retrieval system designed for that use case. Given a 
natural language question about physics methodology or results, the pipeline 
retrieves the most relevant passages from an indexed paper corpus and generates 
a grounded answer using a locally hosted language model. Because the system 
is corpus-agnostic, it generalizes beyond physics — any collection of PDFs or 
arXiv papers can be indexed and queried without modification.

## Approach

Document ingestion supports two input modes — local PDF directories and arXiv 
ID lists — which are processed, chunked with configurable overlap, and embedded 
using a sentence transformer model. Embeddings are stored in a FAISS index for 
fast dense retrieval. A BM25 index runs in parallel for keyword-based sparse 
retrieval, and scores from both are fused into a single ranking before a 
cross-encoder reranker rescores the top candidates.

Retrieved passages are passed as context to a locally hosted language model 
via HuggingFace Transformers with 4-bit quantization, keeping the full pipeline 
self-contained without external API dependencies. All settings — embedding 
model, chunk size, retrieval depth, reranker, LLM — are controlled through a 
single configuration file with no code changes required.

## Pipeline

Ingestion
  Documents are loaded from local PDFs or downloaded from arXiv, 
  extracted page by page, and split into overlapping chunks.

Indexing
  Chunks are embedded using a sentence transformer and stored in a 
  FAISS index for dense retrieval. A BM25 index is built in parallel 
  for keyword-based sparse retrieval.

Retrieval
  At query time, both indexes are searched independently. Scores are 
  fused into a single ranking, and a cross-encoder reranker rescores 
  the top candidates for precision.

Generation
  The top-ranked chunks are passed as context to a locally hosted 
  language model, which generates a grounded answer with source citations.

## Stack

FAISS · sentence-transformers · BM25 · HuggingFace Transformers · PyMuPDF · arXiv API · Python

## Usage
```bash
# Index your corpus (run once)
python build_index.py

# Start querying
python query.py

# Retrieval only, no LLM
python query.py --no-llm
```

Add papers by dropping PDFs into `corpus/pdfs/` or listing arXiv IDs in 
`corpus/arxiv_ids.txt` before indexing.