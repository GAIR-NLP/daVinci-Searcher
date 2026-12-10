import json
import math
import os
import re
import sqlite3
import threading
from typing import List, Optional, Union
import requests

from qwen_agent.tools.base import BaseTool, register_tool

SERPER_KEY = os.environ.get('SERPER_KEY_ID')
SEARCH_BACKEND = os.getenv("SEARCH_BACKEND", "serper").strip().lower()
if SEARCH_BACKEND not in {"serper", "browsecomp_plus"}:
    raise ValueError("SEARCH_BACKEND must be 'serper' or 'browsecomp_plus'")
SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "50"))
if SEARCH_TOP_K < 1:
    raise ValueError("SEARCH_TOP_K must be positive")
SEARCH_FALLBACK_PAGES = int(os.getenv("SEARCH_FALLBACK_PAGES", "1"))
if SEARCH_FALLBACK_PAGES < 0:
    raise ValueError("SEARCH_FALLBACK_PAGES must be nonnegative")
SEARCH_CONNECT_TIMEOUT = float(os.getenv("SEARCH_CONNECT_TIMEOUT", "10"))
SEARCH_READ_TIMEOUT = float(os.getenv("SEARCH_READ_TIMEOUT", "30"))
if not math.isfinite(SEARCH_CONNECT_TIMEOUT) or SEARCH_CONNECT_TIMEOUT <= 0:
    raise ValueError("SEARCH_CONNECT_TIMEOUT must be a positive finite number")
if not math.isfinite(SEARCH_READ_TIMEOUT) or SEARCH_READ_TIMEOUT <= 0:
    raise ValueError("SEARCH_READ_TIMEOUT must be a positive finite number")

BC_PLUS_FTS_INDEX = os.getenv("BC_PLUS_FTS_INDEX", "").strip()
BC_PLUS_SEARCH_URL = os.getenv("BC_PLUS_SEARCH_URL", "").strip().rstrip("/")
_BCP_LOCAL = threading.local()
_BCP_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "of", "on", "or", "that", "the",
    "to", "was", "were", "what", "when", "where", "which", "who",
    "whose", "with",
}


def _bcp_connection():
    if not BC_PLUS_FTS_INDEX:
        raise RuntimeError("BC_PLUS_FTS_INDEX is not configured")
    connection = getattr(_BCP_LOCAL, "connection", None)
    if connection is None:
        connection = sqlite3.connect(
            f"file:{BC_PLUS_FTS_INDEX}?mode=ro&immutable=1",
            uri=True,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        _BCP_LOCAL.connection = connection
    return connection


def _bcp_fts_query(query: str, max_terms: int = 14) -> str:
    terms = []
    seen = set()
    for term in re.findall(r"[\w][\w'-]*", query.lower(), flags=re.UNICODE):
        if len(term) <= 1 or term in _BCP_STOPWORDS or term in seen:
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) >= max_terms:
            break
    if not terms:
        terms = re.findall(r"\w+", query.lower(), flags=re.UNICODE)[:max_terms]
    return " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)


def _truncate_words(text: str, limit: int = 300) -> str:
    words = (text or "").split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]) + " [truncated]"


def contains_chinese_basic(text: str) -> bool:
    return any('\u4E00' <= char <= '\u9FFF' for char in text)


@register_tool("google_search", allow_overwrite=True)
class Search(BaseTool):
    name = "google_search"
    description = (
        f"Searches the fixed BrowseComp-Plus corpus with BM25 and returns up to "
        f"{SEARCH_TOP_K} ranked documents per query. Open bcp:// document links "
        "with read_page; live-web search is disabled for this benchmark."
        if SEARCH_BACKEND == "browsecomp_plus"
        else f"Searches Google using the Serper API and returns up to {SEARCH_TOP_K} "
        "ranked organic results per query. Use read_page on promising URLs."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "array",
                "items": {
                    "type": "string"
                },
                "description": (
                    f"Array of query strings. Include multiple complementary search queries "
                    f"in one call; each query returns up to {SEARCH_TOP_K} ranked results."
                )
            },
        },
        "required": ["query"],
    }

    def __init__(self, cfg: Optional[dict] = None):
        super().__init__(cfg)

    def browsecomp_plus_search(self, query: str):
        try:
            if BC_PLUS_SEARCH_URL:
                response = requests.post(
                    f"{BC_PLUS_SEARCH_URL}/search",
                    json={"query": query, "k": SEARCH_TOP_K},
                    timeout=30,
                )
                response.raise_for_status()
                rows = response.json().get("results") or []
            else:
                match_query = _bcp_fts_query(query)
                if not match_query:
                    return f"No fixed-corpus results found for {query!r}. Try a more general query."
                rows = _bcp_connection().execute(
                    """
                    SELECT docid, url, text, bm25(docs_fts) AS score
                    FROM docs_fts
                    WHERE docs_fts MATCH ?
                    ORDER BY score
                    LIMIT ?
                    """,
                    (match_query, SEARCH_TOP_K),
                ).fetchall()
        except Exception as exc:
            return f"[Search] BrowseComp-Plus fixed-corpus error: {type(exc).__name__}: {exc}"
        if not rows:
            return f"No fixed-corpus results found for {query!r}. Try a more general query."
        rendered = [f"# BrowseComp-Plus BM25 Results for: {query!r}"]
        for rank, row in enumerate(rows, 1):
            docid = str(row["docid"])
            rendered.append(
                f"{rank}. **[Document {docid}](bcp://{docid})** "
                f"(BM25 {float(row['score']):.6f})\n"
                f"   - Source URL: {row['url']}\n"
                f"   - {_truncate_words(row['text'])}"
            )
        return "\n\n".join(rendered)

    def google_search_with_serp(self, query: str):
        if not SERPER_KEY:
            return "[Search] SERPER_KEY_ID is not configured."
        headers = {
            'X-API-KEY': SERPER_KEY,
            'Content-Type': 'application/json'
        }

        if contains_chinese_basic(query):
            base_payload = {
                "q": query,
                "location": "China",
                "gl": "cn",
                "hl": "zh-cn"
            }
        else:
            base_payload = {
                "q": query,
                "location": "United States",
                "gl": "us",
                "hl": "en"
            }

        all_organic = []
        seen_results = set()
        answer_box_info = ""
        # Serper natively accepts ``num``. The normal Search@K path is therefore
        # one successful request, not ceil(K / 10) paginated requests. A bounded
        # fallback page is queried only when the first response contains fewer
        # than K unique organic rows (for example because Serper returned fewer
        # rows or duplicate URLs).
        request_payloads = [{**base_payload, "num": SEARCH_TOP_K}]
        request_payloads.extend(
            {**base_payload, "num": SEARCH_TOP_K, "page": page_num}
            for page_num in range(2, 2 + SEARCH_FALLBACK_PAGES)
        )
        for request_index, request_payload in enumerate(request_payloads):
            if request_index and len(all_organic) >= SEARCH_TOP_K:
                break
            payload = json.dumps(request_payload)

            results = None
            for attempt in range(5):
                try:
                    response = requests.request(
                        "POST",
                        "https://google.serper.dev/search",
                        headers=headers,
                        data=payload,
                        timeout=(SEARCH_CONNECT_TIMEOUT, SEARCH_READ_TIMEOUT),
                    )
                    results = response.json()
                    break
                except Exception as e:
                    print(e)
                    if attempt == 4:
                        if request_index == 0:
                            return f"Google search Timeout, return None, Please try again later."
                        results = None
                    continue

            if results is None or not results.get("organic"):
                continue

            if request_index == 0 and "answerBox" in results:
                answer = results["answerBox"]
                title = answer.get("title", "Answer")
                snippet = answer.get("snippet", "N/A").replace("\n", " ")
                answer_box_info = f"## {title}\n{snippet}\n\n"

            page_organic = results["organic"]
            for item in page_organic:
                identity = item.get("link") or (item.get("title"), item.get("snippet"))
                if identity in seen_results:
                    continue
                seen_results.add(identity)
                all_organic.append(item)
                if len(all_organic) >= SEARCH_TOP_K:
                    break
            if len(all_organic) >= SEARCH_TOP_K:
                break

        try:
            if not all_organic:
                raise Exception(f"No results found for query: '{query}'. Use a less specific query.")

            organic_info = ""
            for i, item in enumerate(all_organic[:SEARCH_TOP_K], 1):
                title = item.get("title", "N/A")
                link = item.get("link", "#")
                snippet = item.get("snippet", "N/A").replace("\n", " ")
                organic_info += f"{i}. **[{title}]({link})**\n   - {snippet}\n"

            content = f"# Search Results for: '{query}'\n\n {answer_box_info} ## Web Results\n\n" + organic_info
            return content
        except:
            return f"No results found for '{query}'. Try with a more general query."

    def call(self, params: Union[str, dict], **kwargs) -> str:
        try:
            query = params["query"]
        except:
            return "[Search] Invalid request format: Input must be a JSON object containing 'query' field"

        search_one = (
            self.browsecomp_plus_search
            if SEARCH_BACKEND == "browsecomp_plus"
            else self.google_search_with_serp
        )
        if isinstance(query, str):
            response = search_one(query)
        else:
            assert isinstance(query, List)
            responses = []
            for q in query:
                responses.append(search_one(q))
            response = "\n=======\n".join(responses)

        return response
