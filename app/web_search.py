import hashlib
from app.config import get_settings


def tavily_search(query: str, max_results: int = 5) -> tuple[list[dict], dict]:
    settings = get_settings()
    if not settings.tavily_api_key:
        return [], {"attempted": False, "succeeded": False, "error": "TAVILY_API_KEY is missing"}
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=settings.tavily_api_key)
        response = client.search(query=query, max_results=max_results, search_depth="advanced")
        normalized = []
        seen_urls = set()
        for item in response.get("results", []):
            url = item.get("url", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            content = item.get("content", "")
            stable_id = hashlib.sha256(url.encode()).hexdigest()[:16]
            normalized.append({
                "id": stable_id,
                "title": item.get("title") or "Untitled web result",
                "url": url,
                "content": content,
            })
        return normalized, {
            "attempted": True, "succeeded": bool(normalized),
            "result_count": len(normalized), "error": None if normalized else "No results returned",
        }
    except Exception as exc:
        return [], {"attempted": True, "succeeded": False, "error": str(exc)}
