import os
import numpy as np
from typing import List, Dict, Any
from dataclasses import dataclass
from rank_bm25 import BM25Okapi
from openai import OpenAI
from pinecone import Pinecone
import cohere
from app.core.config import get_settings

settings = get_settings()

# Init clients
openai_client = OpenAI(api_key=settings.openai_api_key)
pc = Pinecone(api_key=settings.pinecone_api_key)
index = pc.Index(settings.pinecone_index_name)
cohere_client = cohere.ClientV2(api_key=settings.cohere_api_key)


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    filename: str
    chunk_index: int
    dense_score: float
    sparse_score: float
    fused_score: float
    rerank_score: float
    final_rank: int


class HybridRetriever:
    """
    Industry-level retrieval combining:
    1. Dense search — Pinecone vector similarity
    2. Sparse search — BM25 exact term matching
    3. RRF fusion — merges both result lists
    4. Cohere reranking — final relevance scoring
    """

    def __init__(self):
        self.bm25_index = None
        self.bm25_chunks = []  # stores raw chunks for BM25
        self.k_retrieval = settings.top_k_retrieval  # 20
        self.k_rerank = settings.top_k_rerank        # 5
        self.rrf_k = 60  # RRF constant — standard value

    # ── EMBEDDING ──────────────────────────────────────────────────────

    def embed_query(self, query: str) -> List[float]:
        """Embed the user query with the same model used for documents."""
        response = openai_client.embeddings.create(
            model=settings.embedding_model,
            input=query,
        )
        return response.data[0].embedding

    # ── DENSE RETRIEVAL ────────────────────────────────────────────────

    def dense_search(
        self,
        query_embedding: List[float],
        top_k: int,
        filter: Dict = None,
    ) -> List[Dict]:
        """
        Search Pinecone with the query vector.
        Returns top_k most similar chunks.
        """
        results = index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            filter=filter,
        )
        return results.matches

    # ── SPARSE RETRIEVAL (BM25) ────────────────────────────────────────

    def build_bm25_index(self, chunks: List[Dict]) -> None:
        """
        Build BM25 index from a list of chunk dicts.
        Call this after uploading documents.
        """
        self.bm25_chunks = chunks
        tokenized = [chunk["text"].lower().split() for chunk in chunks]
        self.bm25_index = BM25Okapi(tokenized)
        print(f"BM25 index built with {len(chunks)} chunks")

    def sparse_search(self, query: str, top_k: int) -> List[tuple]:
        """
        BM25 search — great for exact terms, names, codes, numbers.
        Returns list of (index, score) tuples.
        """
        if not self.bm25_index:
            return []

        tokenized_query = query.lower().split()
        scores = self.bm25_index.get_scores(tokenized_query)

        # Get top_k indices sorted by score
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    # ── RECIPROCAL RANK FUSION ─────────────────────────────────────────

    def reciprocal_rank_fusion(
        self,
        dense_results: List[Dict],
        sparse_results: List[tuple],
        sparse_chunks: List[Dict],
    ) -> List[Dict]:
        scores = {}
        chunk_map = {}

        # Score dense results
        for rank, match in enumerate(dense_results):
            chunk_id = match.id
            rrf_score = 1.0 / (self.rrf_k + rank + 1)

            scores[chunk_id] = scores.get(chunk_id, 0) + rrf_score
            chunk_map[chunk_id] = {
                "text": match.metadata.get("text", ""),
                "doc_id": match.metadata.get("doc_id", ""),
                "filename": match.metadata.get("filename", ""),
                "chunk_index": int(match.metadata.get("chunk_index", 0)),
                "dense_score": float(match.score),
                "sparse_score": 0.0,
                "fused_score": 0.0,
            }

        # Score sparse results
        for rank, (idx, bm25_score) in enumerate(sparse_results):
            if idx >= len(sparse_chunks):
                continue

            chunk = sparse_chunks[idx]
            doc_id = chunk.get("doc_id", "")
            chunk_index = int(chunk.get("chunk_index", idx))

            chunk_id = f"{doc_id}_{chunk_index}"
            rrf_score = 1.0 / (self.rrf_k + rank + 1)

            scores[chunk_id] = scores.get(chunk_id, 0) + rrf_score

            if chunk_id not in chunk_map:
                chunk_map[chunk_id] = {
                    "text": chunk.get("text", ""),
                    "doc_id": doc_id,
                    "filename": chunk.get("filename", ""),
                    "chunk_index": chunk_index,
                    "dense_score": 0.0,
                    "sparse_score": float(bm25_score),
                    "fused_score": 0.0,
                }
            else:
                chunk_map[chunk_id]["sparse_score"] = float(bm25_score)

        # Sort by fused score descending
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        fused = []
        for chunk_id in sorted_ids:
            chunk_data = chunk_map[chunk_id].copy()
            chunk_data["fused_score"] = scores[chunk_id]
            fused.append(chunk_data)

        return fused

    # ── COHERE RERANKING ───────────────────────────────────────────────

    def rerank(
        self,
        query: str,
        chunks: List[Dict],
        top_n: int,
    ) -> List[RetrievedChunk]:
        """
        Cohere reranker re-scores chunks by actual relevance.
        """
        if not chunks:
            return []

        documents = [chunk["text"] for chunk in chunks]

        response = cohere_client.rerank(
            model="rerank-english-v3.0",
            query=query,
            documents=documents,
            top_n=min(top_n, len(documents)),
        )

        reranked = []
        for rank, result in enumerate(response.results):
            original = chunks[result.index]

            reranked.append(
                RetrievedChunk(
                    text=original["text"],
                    doc_id=original["doc_id"],
                    filename=original["filename"],
                    chunk_index=original["chunk_index"],
                    dense_score=original["dense_score"],
                    sparse_score=original["sparse_score"],
                    fused_score=original["fused_score"],
                    rerank_score=result.relevance_score,
                    final_rank=rank + 1,
                )
            )

        return reranked

    # ── MAIN RETRIEVE ──────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        doc_ids: List[str] = None,
        top_k: int = None,
    ) -> List[RetrievedChunk]:

        if top_k is None:
            top_k = self.k_rerank

        print(f"\n🔍 Retrieving for: '{query}'")

        # Step 1 — embed query
        query_embedding = self.embed_query(query)
        print("✓ Query embedded")

        # Step 2 — dense search
        pinecone_filter = None
        if doc_ids:
            pinecone_filter = {"doc_id": {"$in": doc_ids}}

        dense_results = self.dense_search(
            query_embedding,
            top_k=self.k_retrieval,
            filter=pinecone_filter,
        )
        print(f"✓ Dense search: {len(dense_results)} results")

        # Step 3 — sparse search
        sparse_results = self.sparse_search(
            query,
            top_k=self.k_retrieval,
        )
        print(f"✓ Sparse search: {len(sparse_results)} results")

       # Step 4 — RRF fusion
        fused = self.reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            self.bm25_chunks,
        )
        print(f"✓ RRF fusion: {len(fused)} merged results")

        # Deduplicate fused before reranking
        seen_fused = set()
        deduped_fused = []
        for chunk in fused:
            key = f"{chunk['doc_id']}_{int(chunk['chunk_index'])}"
            if key not in seen_fused:
                seen_fused.add(key)
                deduped_fused.append(chunk)
        print(f"✓ Deduplicated: {len(deduped_fused)} unique chunks")

        # Step 5 — rerank
        reranked = self.rerank(query, deduped_fused[:20], top_n=top_k)

        # Final dedup after rerank
        seen = set()
        deduped_reranked = []
        for chunk in reranked:
            key = f"{chunk.filename}_{chunk.chunk_index}"
            if key not in seen:
                seen.add(key)
                deduped_reranked.append(chunk)

        print(f"✓ Reranked: {len(deduped_reranked)} final chunks")

        for chunk in deduped_reranked:
            print(
                f"  Rank {chunk.final_rank}: "
                f"score={chunk.rerank_score:.3f} | "
                f"{chunk.filename} | chunk {chunk.chunk_index}"
            )

        return deduped_reranked


# Singleton instance
retriever = HybridRetriever()
