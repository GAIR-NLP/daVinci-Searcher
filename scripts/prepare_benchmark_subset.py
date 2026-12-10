#!/usr/bin/env python3
"""Freeze canonical Agents-A1 inputs with the 130-if->200-else-100 rule."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
from pathlib import Path


SEED = 20260825
SPECS = {
    "browsecomp_plus": {
        "rows": 830, "id": "query_id", "question": "query", "answer": "answer",
        "keep": (),
    },
    "hle_tools": {
        "rows": 1811, "id": "id", "question": "question", "answer": "answer",
        "keep": ("Verified_Classes", "category", "raw_subject"),
        "source_revision": "0bc83643672d4f68a5f89998617a639d85e7318b",
    },
    "gaia_text": {
        "rows": 127, "id": "task_id", "question": "task_question",
        "answer": "ground_truth", "keep": ("level", "has_file", "source_index"),
    },
    "xbench_ds_2505": {
        "rows": 100, "id": "task_id", "question": "task_question",
        "answer": "ground_truth", "keep": ("version", "source_index"),
    },
    "xbench_ds_2510": {
        "rows": 100, "id": "task_id", "question": "task_question",
        "answer": "ground_truth", "keep": ("version", "source_index"),
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def target_size(source_rows: int) -> int:
    return 130 if source_rows > 200 else 100


def update_digest_from_file(digest, path: Path) -> None:
    digest.update(path.name.encode("utf-8") + b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)


def validate_existing(output: Path, manifest_path: Path, args) -> bool:
    if not output.exists() and not manifest_path.exists():
        return False
    if not output.is_file() or not manifest_path.is_file():
        raise SystemExit("partial frozen subset exists; refusing to overwrite")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = target_size(SPECS[args.benchmark]["rows"])
    checks = (
        manifest.get("pass") is True,
        manifest.get("benchmark") == args.benchmark,
        manifest.get("seed") == SEED,
        manifest.get("source") == str(args.source.resolve()),
        manifest.get("source_rows") == SPECS[args.benchmark]["rows"],
        manifest.get("target_rows") == expected,
        manifest.get("target_sha256") == sha256(output),
    )
    if SPECS[args.benchmark].get("source_revision"):
        checks = checks + (
            manifest.get("source_revision") == SPECS[args.benchmark]["source_revision"],
        )
    if args.benchmark == "hle_tools":
        image_files = manifest.get("selected_image_files") or {}
        checks = checks + (
            manifest.get("eligible_rows") == 1600,
            manifest.get("excluded_image_rows") == 211,
            manifest.get("selected_image_count") == 0,
            image_files == {},
            not (args.output_dir / "images").exists(),
        )
    if not all(checks):
        raise SystemExit("existing frozen subset/manifest failed identity validation")
    print(json.dumps({
        "pass": True,
        "benchmark": manifest["benchmark"],
        "source_rows": manifest["source_rows"],
        "target_rows": manifest["target_rows"],
        "target_sha256": manifest["target_sha256"],
        "status": "existing_frozen_subset_valid",
    }, ensure_ascii=False))
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=tuple(SPECS), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if not (args.source.is_file() or args.source.is_dir()):
        raise SystemExit(f"source is missing: {args.source}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "standardized_data.jsonl"
    manifest_path = args.output_dir / "manifest.json"
    if validate_existing(output, manifest_path, args):
        return

    spec = SPECS[args.benchmark]
    expected_source_rows = int(spec["rows"])
    expected_target_rows = target_size(expected_source_rows)
    selected_indices = sorted(
        random.Random(SEED).sample(range(expected_source_rows), expected_target_rows)
    )
    selected_set = set(selected_indices)
    source_digest = hashlib.sha256()
    records = []
    source_rows = 0

    selected_rows = []
    if args.source.suffix == ".parquet" or args.source.is_dir():
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise SystemExit(
                "Parquet source requires a preparation Python with pyarrow"
            ) from exc
        if args.source.is_dir():
            parquet_paths = (
                sorted(args.source.glob("Gold_subset*.parquet"))
                + sorted(args.source.glob("Revision_subset*.parquet"))
            )
            if len(parquet_paths) != 10:
                raise SystemExit(
                    f"HLE-Verified source requires exactly 10 Gold/Revision shards; got {len(parquet_paths)}"
                )
            columns = [spec["id"], spec["question"], spec["answer"], *spec["keep"], "json"]
            tables = [pq.read_table(path, columns=columns) for path in parquet_paths]
            table = pa.concat_tables(tables)
            for path in parquet_paths:
                update_digest_from_file(source_digest, path)
        else:
            columns = [spec["id"], spec["question"], spec["answer"], *spec["keep"]]
            table = pq.read_table(args.source, columns=columns)
            update_digest_from_file(source_digest, args.source)
        source_rows = table.num_rows
        if args.benchmark == "hle_tools":
            full_rows = table.select(["json"]).to_pylist()
            eligible_source_indices = [
                index
                for index, row in enumerate(full_rows)
                if not str(json.loads(row["json"]).get("image") or "").strip()
            ]
            if len(eligible_source_indices) != 1600:
                raise SystemExit(
                    "unexpected HLE-Verified text-only ledger: "
                    f"{len(eligible_source_indices)} != 1600"
                )
            selected_indices = sorted(
                random.Random(SEED).sample(
                    eligible_source_indices, target_size(len(eligible_source_indices))
                )
            )
        selected_rows = table.take(pa.array(selected_indices)).to_pylist()
    else:
        with args.source.open("rb") as handle:
            for raw_line in handle:
                source_digest.update(raw_line)
                if not raw_line.strip():
                    continue
                if source_rows in selected_set:
                    selected_rows.append(json.loads(raw_line))
                source_rows += 1

    for selected_index, row in zip(selected_indices, selected_rows):
        item_id = str(row.get(spec["id"]) or "").strip()
        question = str(row.get(spec["question"]) or "").strip()
        answer = str(row.get(spec["answer"]) or "").strip()
        if not item_id or not question or not answer:
            raise SystemExit(
                f"source row {selected_index} lacks nonempty id/question/answer"
            )
        record = {"item_id": item_id, "question": question, "answer": answer}
        for key in spec["keep"]:
            if key in row:
                record[key] = row[key]
        if args.benchmark == "hle_tools":
            payload = json.loads(row["json"])
            for key in ("answer_type", "author_name"):
                if key in payload:
                    record[key] = payload[key]
            image = str(payload.get("image") or "").strip()
            record["has_image"] = bool(image)
            if image:
                raise SystemExit(
                    f"HLE text-only selection unexpectedly included image row {item_id}"
                )
        record["source_index"] = row.get("source_index", selected_index)
        records.append(record)

    if source_rows != expected_source_rows:
        raise SystemExit(
            f"source row count mismatch: {source_rows} != {expected_source_rows}"
        )
    ids = [row["item_id"] for row in records]
    if len(records) != expected_target_rows or len(set(ids)) != expected_target_rows:
        raise SystemExit("sample cardinality or unique-ID gate failed")

    temporary = output.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(output)

    manifest = {
        "pass": True,
        "benchmark": args.benchmark,
        "selection_rule": "source_rows > 200 => 130; otherwise => 100",
        "algorithm": "random.Random(seed).sample(range(source_rows), target_rows); sorted indices",
        "seed": SEED,
        "source": str(args.source.resolve()),
        "source_rows": source_rows,
        "source_sha256": source_digest.hexdigest(),
        "target": str(output.resolve()),
        "target_rows": len(records),
        "unique_ids": len(set(ids)),
        "target_sha256": sha256(output),
        "selected_source_indices": selected_indices,
        "selected_item_ids": ids,
    }
    if spec.get("source_revision"):
        manifest["source_revision"] = spec["source_revision"]
    if args.benchmark == "hle_tools":
        source_classes = collections.Counter(
            str(row["Verified_Classes"]) for row in table.select(["Verified_Classes"]).to_pylist()
        )
        selected_classes = collections.Counter(str(row["Verified_Classes"]) for row in records)
        if source_classes != {"Gold subset": 668, "Revision subset": 1143}:
            raise SystemExit(f"unexpected HLE-Verified class ledger: {dict(source_classes)}")
        if any(row.get("has_image") for row in records):
            raise SystemExit("HLE text-only subset unexpectedly contains an image")
        manifest.update({
            "algorithm": (
                "filter Gold/Revision rows to empty image; "
                "random.Random(seed).sample(eligible source indices, target_rows); "
                "sorted indices"
            ),
            "source_class_counts": dict(source_classes),
            "eligible_filter": "Gold subset or Revision subset, with empty image field",
            "eligible_rows": 1600,
            "excluded_image_rows": 211,
            "selected_class_counts": dict(selected_classes),
            "selected_image_count": sum(bool(row.get("has_image")) for row in records),
            "selected_image_files": {},
        })
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
