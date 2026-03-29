"""
Vector Store
------------
Manages FAISS dense index + optional BM25 sparse index for hybrid retrieval.

Build once with `build()`, then load from disk with `load()` for fast queries.
Retrieval pipeline:
  1. Dense search  — FAISS cosine similarity (top_k_dense candidates)
  2. BM25 search   — keyword overlap scoring (if use_bm25=True)
  3. Hybrid fusion — weighted combination of both scores
  4. Reranking     — cross-encoder rescores top candidates (if use_reranker=True)
"""

import os
import pickle
import numpy as np
import faiss
from pathlib import Path
from typing import List, Tuple
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

from utils.ingest import Document


class VectorStore:
    def __init__(self, config: dict):
        emb_cfg       = config['embedding']
        ret_cfg       = config['retrieval']
        self.store_dir = config['paths']['vectorstore_dir']

        self.top_k_dense  = ret_cfg['top_k_dense']
        self.top_k_rerank = ret_cfg['top_k_rerank']
        self.use_reranker = ret_cfg['use_reranker']
        self.use_bm25     = ret_cfg['use_bm25']
        self.bm25_weight  = ret_cfg['bm25_weight']

        print(f"Loading embedding model: {emb_cfg['model_name']}")
        self.embedder = SentenceTransformer(emb_cfg['model_name'])

        self.reranker = None
        if self.use_reranker:
            print(f"Loading reranker: {ret_cfg['reranker_model']}")
            self.reranker = CrossEncoder(ret_cfg['reranker_model'])

        self.index  = None
        self.chunks = []
        self.bm25   = None

    # ── Build ─────────────────────────────────────────────────────

    def build(self, chunks: List[Document]):
        """Embed all chunks, build FAISS index and BM25 index, save to disk."""
        print(f"\nEmbedding {len(chunks)} chunks...")
        texts      = [c.text for c in chunks]
        embeddings = self.embedder.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True   # cosine similarity via inner product
        ).astype(np.float32)

        dim        = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)   # inner product = cosine (normalized)
        self.index.add(embeddings)
        self.chunks = chunks

        if self.use_bm25:
            print("Building BM25 index...")
            tokenized = [t.lower().split() for t in texts]
            self.bm25 = BM25Okapi(tokenized)

        self._save()
        print(f"Vector store built — {self.index.ntotal} vectors")

    # ── Persist ───────────────────────────────────────────────────

    def _save(self):
        Path(self.store_dir).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index,
                          os.path.join(self.store_dir, 'index.faiss'))
        with open(os.path.join(self.store_dir, 'chunks.pkl'), 'wb') as f:
            pickle.dump(self.chunks, f)
        if self.bm25:
            with open(os.path.join(self.store_dir, 'bm25.pkl'), 'wb') as f:
                pickle.dump(self.bm25, f)
        print(f"Saved vector store → {self.store_dir}")

    def load(self):
        """Load existing index from disk — skip rebuilding."""
        index_path  = os.path.join(self.store_dir, 'index.faiss')
        chunks_path = os.path.join(self.store_dir, 'chunks.pkl')

        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"No vector store found at {self.store_dir}. "
                "Run: python build_index.py first."
            )

        self.index = faiss.read_index(index_path)
        with open(chunks_path, 'rb') as f:
            self.chunks = pickle.load(f)

        bm25_path = os.path.join(self.store_dir, 'bm25.pkl')
        if self.use_bm25 and os.path.exists(bm25_path):
            with open(bm25_path, 'rb') as f:
                self.bm25 = pickle.load(f)

        print(f"Loaded vector store — {self.index.ntotal} vectors, "
              f"{len(self.chunks)} chunks")

    def is_built(self) -> bool:
        return os.path.exists(os.path.join(self.store_dir, 'index.faiss'))

    # ── Retrieve ──────────────────────────────────────────────────

    def retrieve(self, query: str) -> List[Tuple[Document, float]]:
        """
        Full retrieval pipeline:
          dense search → hybrid fusion → reranking
        Returns list of (Document, score) sorted by relevance.
        """
        query_emb = self.embedder.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)

        # Dense retrieval
        scores, indices = self.index.search(query_emb, self.top_k_dense)
        dense_scores = {int(idx): float(score)
                        for idx, score in zip(indices[0], scores[0])
                        if idx != -1}

        # BM25 retrieval
        if self.use_bm25 and self.bm25:
            bm25_raw    = self.bm25.get_scores(query.lower().split())
            top_bm25    = np.argsort(bm25_raw)[::-1][:self.top_k_dense]
            max_bm25    = max(bm25_raw[top_bm25]) + 1e-9
            bm25_scores = {int(i): float(bm25_raw[i]) / max_bm25
                           for i in top_bm25}
        else:
            bm25_scores = {}

        # Hybrid fusion
        all_indices = set(dense_scores) | set(bm25_scores)
        fused = {}
        for i in all_indices:
            d = dense_scores.get(i, 0.0)
            b = bm25_scores.get(i, 0.0)
            fused[i] = (1 - self.bm25_weight) * d + self.bm25_weight * b

        # Sort and take top candidates
        candidates = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        candidates = candidates[:self.top_k_dense]

        # Reranking
        if self.use_reranker and self.reranker and len(candidates) > 0:
            pairs  = [(query, self.chunks[i].text) for i, _ in candidates]
            rscores = self.reranker.predict(pairs)
            ranked  = sorted(zip(candidates, rscores),
                             key=lambda x: x[1], reverse=True)
            results = [(self.chunks[i], float(s))
                       for (i, _), s in ranked[:self.top_k_rerank]]
        else:
            results = [(self.chunks[i], score)
                       for i, score in candidates[:self.top_k_rerank]]

        return results
