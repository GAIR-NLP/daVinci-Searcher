#!/usr/bin/env python3
"""Read-only BrowseComp-Plus SQLite FTS5 search/open service."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "of", "on", "or", "that", "the",
    "to", "was", "were", "what", "when", "where", "which", "who",
    "whose", "with",
}


def fts_query(query: str, max_terms: int = 14) -> str:
    terms = []
    seen = set()
    for term in re.findall(r"[\w][\w'-]*", query.lower(), flags=re.UNICODE):
        if len(term) <= 1 or term in STOPWORDS or term in seen:
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) >= max_terms:
            break
    if not terms:
        terms = re.findall(r"\w+", query.lower(), flags=re.UNICODE)[:max_terms]
    return " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)


def truncate_words(text: str, limit: int = 300) -> str:
    words = (text or "").split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]) + " [truncated]"


class Service:
    def __init__(self, index: Path):
        self.index = index.resolve()
        with self.connect() as connection:
            self.corpus_size = int(connection.execute("SELECT COUNT(*) FROM docs").fetchone()[0])

    def connect(self):
        connection = sqlite3.connect(
            f"file:{self.index}?mode=ro&immutable=1", uri=True, timeout=30
        )
        connection.row_factory = sqlite3.Row
        return connection

    def search(self, query: str, k: int):
        match_query = fts_query(query)
        if not match_query:
            return []
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT docid, url, text, bm25(docs_fts) AS score
                FROM docs_fts WHERE docs_fts MATCH ? ORDER BY score LIMIT ?
                """,
                (match_query, k),
            ).fetchall()
        return [
            {
                "docid": str(row["docid"]),
                "url": row["url"],
                "text": truncate_words(row["text"]),
                "score": float(row["score"]),
            }
            for row in rows
        ]

    def open(self, docid: str | None, url: str | None):
        with self.connect() as connection:
            if docid:
                row = connection.execute(
                    "SELECT docid, url, text FROM docs WHERE docid = ?", (docid,)
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT docid, url, text FROM docs WHERE url = ? LIMIT 1", (url,)
                ).fetchone()
        return None if row is None else dict(row)


def handler_factory(service: Service):
    class Handler(BaseHTTPRequestHandler):
        server_version = "BCPlusFTS/1.0"

        def send_json(self, status: int, payload: dict):
            body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in {"/health", "/stats"}:
                self.send_json(200, {
                    "status": "healthy",
                    "backend": "browsecomp_plus_sqlite_fts5",
                    "corpus_size": service.corpus_size,
                    "index": str(service.index),
                })
            else:
                self.send_json(404, {"error": "not_found"})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                if self.path == "/search":
                    query = str(payload.get("query") or "").strip()
                    k = int(payload.get("k", 5))
                    if not query or not 1 <= k <= 100:
                        raise ValueError("query must be nonempty and k must be in [1, 100]")
                    self.send_json(200, {"results": service.search(query, k)})
                    return
                if self.path == "/open":
                    docid = str(payload.get("docid") or "").strip() or None
                    url = str(payload.get("url") or "").strip() or None
                    if not docid and not url:
                        raise ValueError("docid or url is required")
                    row = service.open(docid, url)
                    self.send_json(200 if row else 404, {"document": row})
                    return
                self.send_json(404, {"error": "not_found"})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self.send_json(400, {"error": f"{type(exc).__name__}: {exc}"})
            except Exception as exc:
                self.send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, format_, *args):
            print(f"{self.log_date_time_string()} {self.address_string()} {format_ % args}", flush=True)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18322)
    args = parser.parse_args()
    if not args.index.is_file():
        raise SystemExit(f"missing index: {args.index}")
    service = Service(args.index)
    if service.corpus_size != 100195:
        raise SystemExit(f"unexpected corpus size: {service.corpus_size} != 100195")
    server = ThreadingHTTPServer((args.host, args.port), handler_factory(service))
    print(json.dumps({"ready": True, "host": args.host, "port": args.port,
                      "corpus_size": service.corpus_size, "index": str(service.index)}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
