"""Judge saved generation rollouts without issuing new agent/model generations."""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from inference.common import APPENDED_TEXT, load_jsonl_stable
from inference.config import ensure_run_manifest, file_sha256, validate_judge
from .run_evaluation import SelfConsistentJudge, run_one_pass, write_summary


class SavedRollouts:
    def __init__(self, rows):
        self.rows = iter(rows)

    def _run(self, task, _model):
        result = copy.deepcopy(next(self.rows))
        result["answer"] = task["item"]["answer"]
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-file", required=True, type=Path)
    parser.add_argument("--summary-file", required=True, type=Path)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--judge-workers", type=int, default=10)
    args = parser.parse_args()
    if min(args.max_workers, args.judge_workers) < 1:
        parser.error("worker counts must be positive")
    validate_judge()
    gold_rows, predictions = load_jsonl_stable(args.dataset), load_jsonl_stable(args.predictions)
    gold = {str(row["item_id"]): row for row in gold_rows}
    if not gold or len(gold) != len(gold_rows) or any(not str(row.get("answer") or "").strip() for row in gold_rows):
        parser.error("Dataset requires unique IDs and nonempty gold answers")
    ids = [str(row["item_id"]) for row in predictions]
    if len(ids) != len(set(ids)) or set(ids) != set(gold):
        parser.error("Predictions must cover exactly the dataset IDs once each")
    cardinalities = {len(row.get("rollouts") or []) for row in predictions}
    if len(cardinalities) != 1 or 0 in cardinalities:
        parser.error("Every prediction row must contain the same positive number of rollouts")
    pass_k = cardinalities.pop()
    tasks = []
    for row in predictions:
        item = copy.deepcopy(gold[str(row["item_id"])])
        expected = item["question"] + APPENDED_TEXT
        if row["question"] != expected:
            parser.error(f"Prediction question mismatch for {row['item_id']}")
        if sorted(r.get("rollout_index") for r in row["rollouts"]) != list(range(pass_k)):
            parser.error("Rollout indices must be exactly 0 through k-1")
        task = {"item": {**item, "question": expected}, "judge_question": item["question"]}
        tasks.append((row, task))
    ensure_run_manifest(args.output_file, {
        "schema": 1, "kind": "score_saved_predictions", "predictions_sha256": file_sha256(args.predictions),
        "dataset_sha256": file_sha256(args.dataset), "pass_k": pass_k,
        "judge_model": os.environ["JUDGE_MODEL_NAME"], "judge_base": os.environ["JUDGE_API_BASE"],
    })
    existing = load_jsonl_stable(args.output_file) if args.output_file.exists() else []
    completed = {str(row["item_id"]) for row in existing}
    if len(completed) != len(existing) or not completed <= set(gold):
        parser.error("Invalid resume ledger IDs")
    judge = SelfConsistentJudge(model=os.environ["JUDGE_MODEL_NAME"], base_url=os.environ["JUDGE_API_BASE"],
                                api_key=os.environ["JUDGE_API_KEY"], concurrency=args.judge_workers,
                                max_request_attempts=3)

    def score(row, task):
        agent = SavedRollouts(sorted(row["rollouts"], key=lambda r: r["rollout_index"]))
        result = run_one_pass(agent, task, row.get("generation_model", "saved"), pass_k, judge)
        result["generation_model"] = row.get("generation_model")
        return result

    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = [pool.submit(score, row, task) for row, task in tasks if str(row["item_id"]) not in completed]
        for future in as_completed(futures):
            row = future.result()
            with args.output_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"Scored {row['item_id']}", flush=True)
    args.summary_file.parent.mkdir(parents=True, exist_ok=True)
    write_summary(args.summary_file, load_jsonl_stable(args.output_file), set(gold), f"pass@{pass_k}", pass_k)


if __name__ == "__main__":
    main()
