from google.adk.tools import ToolContext

from RAG.hybrid_search import HybridRetriever

retriever = HybridRetriever()


def search_knowledge_base(query: str, tool_context: ToolContext) -> dict:
    """Search the user's uploaded documents. Use only for questions about them."""

    # user_id comes from the login session, never from the model
    hits = retriever.retrieve(query=query, user_id=int(tool_context.user_id), top_k=5)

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