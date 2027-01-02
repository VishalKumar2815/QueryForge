import os

import requests
from dotenv import load_dotenv

load_dotenv()


def web_search(query: str) -> dict:
    """Search the web for current information: news, prices, recent events."""
    try:
        res = requests.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
            json={"query": query, "max_results": 5},
            timeout=10,
        )
        res.raise_for_status()
        return {"status": "ok", "results": [
            {"title": r["title"], "url": r["url"], "text": r["content"][:800]}
            for r in res.json()["results"]]}
    except (requests.RequestException, KeyError, ValueError) as e:
        return {"status": "error", "message": str(e)}