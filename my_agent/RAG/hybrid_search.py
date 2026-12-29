"""
Hybrid search + reranking on Neon Postgres:

    pgvector (dense) ──┐
                       ├─► RRF fusion ─► cross-encoder ─► top `top_k`
    full-text (sparse) ┘
"""
from typing import List, Dict, Any, Optional

from fastembed.rerank.cross_encoder import TextCrossEncoder

from RAG.Embeddings import Embedder
from RAG.Vector_store import VectorDB


class HybridRetriever:
    def __init__(
        self,
        Vectordb: Optional[VectorDB] = None,
        embedder: Optional[Embedder] = None,
        use_reranker: bool = True,
        reranker_model: str = "BAAI/bge-reranker-base",  # small/fast; try "BAAI/bge-reranker-base" for accuracy
    ):
        self.vectorstore = Vectordb or VectorDB()
        self.embedder = embedder or Embedder()

        self.reranker = None
        if use_reranker:
            try:
                self.reranker = TextCrossEncoder(model_name=reranker_model)
                print("Reranker loaded ✅")
            except Exception as E:
                print("Reranker failed to load, continuing without it ❌")
                print(E)

    # ------------------------------------------------------------- reranking
    def _rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.reranker or not results:
            return results
        try:
            scores = list(self.reranker.rerank(query, [r["content"] for r in results]))
            for r, s in zip(results, scores):
                r["rerank_score"] = float(s)
            return sorted(results, key=lambda r: r["rerank_score"], reverse=True)
        except Exception as E:
            print("Reranking failed, using RRF order ❌")
            print(E)
            return results

    # ---------------------------------------------------------------- hybrid
    def retrieve(
        self,
        query: str,
        user_id: int,
        top_k: int = 5,
        candidate_k: int = 20,
        rerank_k: int = 10,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        min_rerank_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        q_emb = self.embedder.embed_text([query])[0]
        dense = self.vectorstore.dense_search(q_emb, user_id, candidate_k)
        sparse = self.vectorstore.keyword_search(query, user_id, candidate_k)

        found: Dict[int, Dict[str, Any]] = {}
        for rows, weight, rank_key in ((dense, dense_weight, "dense_rank"),
                                       (sparse, sparse_weight, "sparse_rank")):
            for rank, row in enumerate(rows, start=1):
                item = found.setdefault(row["id"], {
                    "ids": row["id"], "content": row["content"], "metadata": row["metadata"],
                    "hybrid_score": 0.0, "cosine_similarity": None,
                    "dense_rank": None, "sparse_rank": None,
                })
                item["hybrid_score"] += weight / (rrf_k + rank)
                item[rank_key] = rank
                if rank_key == "dense_rank":
                    item["cosine_similarity"] = float(row["score"])

        pool = max(rerank_k, top_k) if self.reranker else top_k
        candidates = sorted(found.values(), key=lambda r: r["hybrid_score"], reverse=True)[:pool]
        final = self._rerank(query, candidates)

        if min_rerank_score is not None:
            final = [r for r in final if r.get("rerank_score", float("inf")) >= min_rerank_score]

        return final[:top_k]