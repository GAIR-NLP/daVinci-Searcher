"""Build the SQLite FTS5 corpus schema consumed by the Search/read_page tools."""

import argparse
import os
import sqlite3
from pathlib import Path

from .prepare_dataset import iter_records


def build_index(corpus: Path, output: Path, expected_docs: int | None = 100195) -> int:
    if output.exists():
        raise ValueError(f"Index already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".building-{os.getpid()}")
    if temporary.exists():
        raise ValueError(f"Build staging file already exists: {temporary}")
    connection = sqlite3.connect(temporary)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("CREATE TABLE docs (docid TEXT PRIMARY KEY, url TEXT NOT NULL, text TEXT NOT NULL)")
        connection.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(docid UNINDEXED, url UNINDEXED, text, tokenize='unicode61')")
        count = 0
        batch = []

        def insert(rows):
            connection.executemany("INSERT INTO docs VALUES (?, ?, ?)", rows)
            connection.executemany("INSERT INTO docs_fts VALUES (?, ?, ?)", rows)

        for row in iter_records(corpus, ["docid", "url", "text"]):
            if row.get("docid") is None or not str(row["docid"]).strip():
                raise ValueError("Corpus document has no docid")
            batch.append((str(row["docid"]), row.get("url") or "", row.get("text") or ""))
            count += 1
            if len(batch) == 2000:
                insert(batch)
                batch.clear()
                print(f"Indexed {count} documents", flush=True)
        if batch:
            insert(batch)
        if not count or (expected_docs is not None and count != expected_docs):
            raise ValueError(f"Unexpected corpus size: {count}; expected {expected_docs}")
        connection.execute("CREATE INDEX docs_url ON docs(url)")
        connection.commit()
        assert connection.execute("SELECT COUNT(*) FROM docs_fts").fetchone()[0] == count
        connection.execute("PRAGMA optimize")
    except BaseException:
        connection.close()
        temporary.unlink(missing_ok=True)
        raise
    connection.close()
    # Publish without overwriting another process's completed index.
    os.link(temporary, output)
    temporary.unlink()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="Parquet directory or JSONL corpus")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-docs", type=int, default=100195)
    args = parser.parse_args()
    count = build_index(args.corpus, args.output, args.expected_docs)
    print(f"Ready: {args.output}; documents={count}; bytes={args.output.stat().st_size}")


if __name__ == "__main__":
    main()
