import json
import os
import sqlite3
import threading
import time
from typing import List, Union

import requests
import tiktoken
from openai import OpenAI
from qwen_agent.tools.base import BaseTool, register_tool
from .prompt import EXTRACTOR_PROMPT

VISIT_SERVER_TIMEOUT = int(os.getenv("VISIT_SERVER_TIMEOUT", 200))
WEBCONTENT_MAXLENGTH = int(os.getenv("WEBCONTENT_MAXLENGTH", 150000))
VISIT_BACKEND = os.getenv("VISIT_BACKEND", "serper").strip().lower()
if VISIT_BACKEND not in {"serper", "jina", "browsecomp_plus"}:
    raise ValueError("VISIT_BACKEND must be 'serper', 'jina', or 'browsecomp_plus'")
BC_PLUS_FTS_INDEX = os.getenv("BC_PLUS_FTS_INDEX", "").strip()
BC_PLUS_SEARCH_URL = os.getenv("BC_PLUS_SEARCH_URL", "").strip().rstrip("/")
_BCP_LOCAL = threading.local()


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


def truncate_to_tokens(text: str, max_tokens: int = 95000) -> str:
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text
    truncated_tokens = tokens[:max_tokens]
    return encoding.decode(truncated_tokens)


@register_tool('read_page', allow_overwrite=True)
class Visit(BaseTool):
    name = 'read_page'
    description = f"""
    Read webpage content and generate an evidence-grounded summary for a user
    goal. Full-page content is extracted with the configured {VISIT_BACKEND}
    backend (Serper by default; Jina is supported), then a summarization model
    extracts relevant evidence and a concise summary.
    """
    parameters = {
        "type": "object",
        "properties": {
            "url": {
                "type": ["string", "array"],
                "items": {
                    "type": "string"
                },
                "minItems": 1,
                "description": "The URL(s) of the webpage(s) to visit. Can be a single URL or an array of URLs."
            },
            "goal": {
                "type": "string",
                "description": "The goal of the visit for webpage(s)."
            }
        },
        "required": ["url", "goal"]
    }

    def call(self, params: Union[str, dict], **kwargs) -> str:
        try:
            url = params["url"]
            goal = params["goal"]
        except:
            return "[read_page] Invalid request format: Input must be a JSON object containing 'url' and 'goal' fields"

        if isinstance(url, str) and url.startswith('['):
            url = url[2:-2]

        if isinstance(url, str):
            response = self.readpage(url, goal)
        else:
            response = []
            assert isinstance(url, List)
            start_time = time.time()
            for u in url:
                if time.time() - start_time > 900:
                    cur_response = self._format_error_response(
                        u, goal, "extract_error", "multi_url_time_budget_exceeded"
                    )
                else:
                    try:
                        cur_response = self.readpage(u, goal)
                    except Exception as e:
                        cur_response = self._format_error_response(
                            u, goal, "extract_error", f"{type(e).__name__}: {e}"
                        )
                response.append(cur_response)
            response = "\n=======\n".join(response)

        print(f'Summary Length {len(response)}; Summary Content {response}')
        return response.strip()

    def call_server(self, msgs, max_retries=2):
        api_key = os.environ.get("SUMMARY_API_KEY")
        url_llm = os.environ.get("SUMMARY_API_BASE")
        model_name = os.environ.get("SUMMARY_MODEL_NAME", "")
        client = OpenAI(
            api_key=api_key,
            base_url=url_llm,
        )
        for attempt in range(max_retries):
            try:
                chat_response = client.chat.completions.create(
                    model=model_name,
                    messages=msgs,
                    temperature=0.7
                )
                content = chat_response.choices[0].message.content
                if content:
                    try:
                        json.loads(content)
                    except:
                        left = content.find('{')
                        right = content.rfind('}')
                        if left != -1 and right != -1 and left <= right:
                            content = content[left:right+1]
                    return content
            except Exception as e:
                time.sleep(10)
                print(e)
                if attempt == (max_retries - 1):
                    return ""
                continue

    def jina_readpage(self, url: str) -> str:
        jina_api_key = os.getenv("JINA_API_KEYS", "")
        headers = {"Accept": "text/plain"}
        # Jina's public Reader accepts unauthenticated requests, while an empty
        # Bearer token is rejected as an invalid credential.  Preserve the
        # authenticated upstream path when a key is configured.
        if jina_api_key:
            headers["Authorization"] = f"Bearer {jina_api_key}"
        max_retries = 3
        timeout = 500

        for attempt in range(max_retries):
            try:
                response = requests.get(
                    f"https://r.jina.ai/{url}",
                    headers=headers,
                    timeout=timeout
                )
                if response.status_code == 200:
                    webpage_content = response.text
                    return webpage_content
                else:
                    print(f"Jina API Error: Status {response.status_code}, Response: {response.text}")
                    if attempt == max_retries - 1:
                        return f"[read_page] Failed to read page: HTTP {response.status_code}"
            except Exception as e:
                time.sleep(0.5)
                print(f"Jina API Request Error (attempt {attempt + 1}): {str(e)}")
                if attempt == max_retries - 1:
                    return f"[read_page] Failed to read page: {str(e)}"

        return "[read_page] Failed to read page after all retries"

    def serper_readpage(self, url: str) -> str:
        serper_key = (os.getenv("SERPER_KEY_ID") or os.getenv("SERPER_API_KEY") or "").strip()
        if not serper_key:
            return "[read_page] Failed to read page: SERPER_KEY_ID is not configured"
        headers = {"X-API-KEY": serper_key, "Content-Type": "application/json"}
        max_retries = int(os.getenv("VISIT_EXTRACT_MAX_RETRIES", "3"))
        timeout = int(os.getenv("VISIT_EXTRACT_TIMEOUT", str(VISIT_SERVER_TIMEOUT)))
        last_error = "unknown error"
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    "https://scrape.serper.dev/",
                    headers=headers,
                    json={"url": url, "includeMarkdown": True},
                    timeout=timeout,
                )
                if response.status_code != 200:
                    last_error = f"HTTP {response.status_code}: {response.text[:500]}"
                else:
                    payload = response.json()
                    content = payload.get("markdown") or payload.get("text") or ""
                    if isinstance(content, str) and content.strip():
                        return content
                    last_error = "Serper returned empty markdown/text content"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max_retries:
                time.sleep(min(0.5 * (attempt + 1), 2.0))
        return f"[read_page] Failed to read page: {last_error}"

    def browsecomp_plus_readpage(self, url: str) -> str:
        """Open only documents from the frozen BrowseComp-Plus corpus."""
        target = (url or "").strip()
        try:
            if BC_PLUS_SEARCH_URL:
                if target.startswith("bcp://"):
                    payload = {
                        "docid": target[len("bcp://"):].split("?", 1)[0].strip("/")
                    }
                else:
                    payload = {"url": target}
                response = requests.post(
                    f"{BC_PLUS_SEARCH_URL}/open", json=payload, timeout=30
                )
                if response.status_code == 404:
                    row = None
                else:
                    response.raise_for_status()
                    row = response.json().get("document")
            else:
                connection = _bcp_connection()
                if target.startswith("bcp://"):
                    docid = target[len("bcp://"):].split("?", 1)[0].strip("/")
                    row = connection.execute(
                        "SELECT docid, url, text FROM docs WHERE docid = ?", (docid,)
                    ).fetchone()
                else:
                    row = connection.execute(
                        "SELECT docid, url, text FROM docs WHERE url = ? LIMIT 1", (target,)
                    ).fetchone()
        except Exception as exc:
            return f"[read_page] Failed to read fixed corpus: {type(exc).__name__}: {exc}"
        if row is None:
            return f"[read_page] Failed to read page: fixed-corpus document not found: {target}"
        return (
            f"BrowseComp-Plus document ID: {row['docid']}\n"
            f"Original source URL: {row['url']}\n\n{row['text']}"
        )

    def extract_readpage(self, url: str) -> str:
        if VISIT_BACKEND == "browsecomp_plus":
            return self.browsecomp_plus_readpage(url)
        if VISIT_BACKEND == "serper":
            return self.serper_readpage(url)
        return self.jina_readpage(url)

    def html_readpage(self, url: str) -> str:
        max_attempts = 1
        last_error = "[read_page] Failed to read page: unknown extraction error"
        for attempt in range(max_attempts):
            content = self.extract_readpage(url)
            if content and not content.startswith("[read_page] Failed") and content != "[read_page] Empty content." and not content.startswith("[document_parser]"):
                return content
            if content:
                last_error = content
        return last_error

    def readpage(self, url: str, goal: str) -> str:
        max_retries = int(os.getenv('VISIT_SERVER_MAX_RETRIES', 1))
        content = self.html_readpage(url)

        if content and not content.startswith("[read_page] Failed") and content != "[read_page] Empty content." and not content.startswith("[document_parser]"):
            content = truncate_to_tokens(content, max_tokens=95000)
            messages = [{"role": "user", "content": EXTRACTOR_PROMPT.format(webpage_content=content, goal=goal)}]
            raw = self.call_server(messages, max_retries=max_retries) or ""
            summary_retries = 3
            while len(raw) < 10 and summary_retries >= 0:
                truncate_length = int(0.7 * len(content)) if summary_retries > 0 else 25000
                status_msg = (
                    f"[read_page] Summary url[{url}] "
                    f"attempt {3 - summary_retries + 1}/3, "
                    f"content length: {len(content)}, "
                    f"truncating to {truncate_length} chars"
                ) if summary_retries > 0 else (
                    f"[read_page] Summary url[{url}] failed after 3 attempts, "
                    f"final truncation to 25000 chars"
                )
                print(status_msg)
                content = content[:truncate_length]
                extraction_prompt = EXTRACTOR_PROMPT.format(
                    webpage_content=content,
                    goal=goal
                )
                messages = [{"role": "user", "content": extraction_prompt}]
                raw = self.call_server(messages, max_retries=max_retries) or ""
                summary_retries -= 1

            parse_retry_times = 0
            if isinstance(raw, str):
                raw = raw.replace("```json", "").replace("```", "").strip()
            while parse_retry_times < 3:
                try:
                    parsed = json.loads(raw)
                    if not isinstance(parsed, dict) or not all(
                        key in parsed for key in ("evidence", "summary")
                    ):
                        raise ValueError("summary response lacks evidence/summary fields")
                    raw = parsed
                    break
                except:
                    raw = self.call_server(messages, max_retries=max_retries) or ""
                    parse_retry_times += 1

            if parse_retry_times >= 3:
                useful_information = self._format_error_response(
                    url, goal, "summary_error", "summary_json_parse_exhausted"
                )
            else:
                useful_information = f"The useful information in {url} for user goal {goal} as follows: \n\n"
                useful_information += "Evidence in page: \n" + str(raw["evidence"]) + "\n\n"
                useful_information += "Summary: \n" + str(raw["summary"]) + "\n\n"

            if len(useful_information) < 10 and summary_retries < 0:
                print("[read_page] Could not generate valid summary after maximum retries")
                useful_information = "[read_page] Failed to read page"

            return useful_information
        else:
            return self._format_error_response(url, goal, "extract_error", content)

    def _format_error_response(self, url, goal, error_type="extract_error", detail=""):
        if error_type not in {"extract_error", "summary_error"}:
            raise ValueError(f"unsupported read_page error type: {error_type}")
        useful_information = f"[read_page] {error_type}\n"
        useful_information += f"URL: {url}\nGoal: {goal}\n"
        useful_information += f"Detail: {detail or 'unspecified'}\n\n"
        if error_type == "extract_error":
            useful_information += "Evidence in page: \nThe webpage content could not be extracted.\n\n"
            useful_information += "Summary: \nNo page evidence is available; search for or visit another source.\n\n"
        else:
            useful_information += "Evidence in page: \nThe page was extracted, but the summarization response was invalid.\n\n"
            useful_information += "Summary: \nNo reliable summary is available; search for or visit another source.\n\n"
        return useful_information
