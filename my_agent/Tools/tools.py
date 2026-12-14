from RAG.Retriever import DOCRetriever



retriever = DOCRetriever()

def search_knowledge_base(query: str) -> dict:
    """Search company documents for relevant information."""

    hits = retriever.retrieve(query=query, top_k=5)

    if not hits:
        return {
            "status": "no_results",
            "results": []
        }

    return {
        "status": "ok",
        "results": [
            {
                "chunk_id": doc["ids"],
                "text": doc["content"],
                "source": doc["metadata"].get("Source"),
                "score": float(doc["similarity_score"]),
                "rank": doc["rank"]
            }
            for doc in hits
        ]
    }
