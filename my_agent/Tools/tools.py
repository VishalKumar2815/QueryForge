from google.adk.tools import ToolContext

from RAG.hybrid_search import HybridRetriever

retriever = HybridRetriever()




from cachetools import TTLCache

_cache = TTLCache(maxsize=500, ttl=300)   # 5 minute

def cached_retrieve(query: str, user_id: int):
    key = (user_id, " ".join(query.lower().split()))
    hits = _cache.get(key)
    if hits is None:
        hits = retriever.retrieve(query=query, user_id=user_id, top_k=5)
        _cache[key] = hits
    return hits

def clear_user_cache(user_id: int):
    for key in [k for k in list(_cache) if k[0] == user_id]:
        _cache.pop(key, None)



def search_knowledge_base(query: str, tool_context: ToolContext) -> dict:
    """Search the user's uploaded documents. Use only for questions about them."""

    # user_id comes from the login session, never from the model
    hits = cached_retrieve(query=query, user_id=int(tool_context.user_id))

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