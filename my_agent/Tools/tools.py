# from RAG.Retriever import DOCRetriever
from RAG.hybrid_search import HybridRetriever



# retriever = DOCRetriever()
retriever = HybridRetriever(use_reranker=True, reranker_model="BAAI/bge-reranker-base")


def search_knowledge_base(query: str) -> dict:
    """Search the user's uploaded documents. Use only for questions about them."""

    hits = retriever.retrieve(query=query, top_k=5)

    if not hits:
        return {"status": "no_results", "results": []}

    return {
        "status": "ok",
        "results": [
            {
                "chunk_id": doc["ids"],
                "text": doc["content"],
                "source": doc["metadata"].get("Source"),
                "score": float(doc.get("rerank_score", doc["hybrid_score"])),
                "rank": rank,
            }
            for rank, doc in enumerate(hits, start=1)
        ],
    }
