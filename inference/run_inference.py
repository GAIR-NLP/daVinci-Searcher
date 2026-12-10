#!/usr/bin/env python3
"""Pass@K trajectory generation with endpoint-local rolling rollout pools."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterator

from inference.config import (model_path, validate_runtime, ensure_run_manifest, run_configuration)

from .common import (
    APPENDED_TEXT,
    MultiTurnReactAgent,
    TOOL_MAP,
    build_endpoint_agents,
    format_discard_reason,
    has_format_valid_answer,
    load_jsonl_stable,
    serialize_messages,
)

ROLLOUT_SCHEDULER = "endpoint_local_rolling_pool_v1"


def generate_rollout(
    agent: MultiTurnReactAgent,
    task: dict[str, Any],
    model: str,
    rollout_index: int,
) -> dict[str, Any]:
    started = time.time()
    try:
        result = agent._run(copy.deepcopy(task), model)
        result["messages"] = serialize_messages(result.get("messages") or [])
    except Exception as exc:
        traceback.print_exc()
        result = {
            "question": task["item"]["question"],
            "answer": task["item"].get("answer", ""),
            "messages": [],
            "prediction": "",
            "termination": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    valid = has_format_valid_answer(result)
    rollout = copy.deepcopy(result)
    rollout.update({
        "rollout_index": rollout_index,
        "wall_seconds": time.time() - started,
        "format_valid": valid,
        "outcome": "FORMAT_VALID" if valid else "FORMAT_INVALID",
        "error_reason": None if valid else format_discard_reason(result),
        "_pool_started_at": started,
    })
    return rollout


def build_sample_row(
    task: dict[str, Any],
    model: str,
    pass_k: int,
    max_context_tokens: int,
    context_encoding: str,
    endpoint_concurrency: int,
    endpoint_id: str,
    rollouts: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(rollouts) != pass_k:
        raise RuntimeError(
            f"sample {task['item']['item_id']} has {len(rollouts)} rollouts; expected {pass_k}"
        )
    rollouts.sort(key=lambda row: int(row["rollout_index"]))
    started = min(float(row.pop("_pool_started_at")) for row in rollouts)
    return {
        "item_id": task["item"]["item_id"],
        "question": task["item"]["question"],
        "answer": task["item"].get("answer", ""),
        "sampling_protocol": f"pass@{pass_k}",
        "generation_endpoint_id": endpoint_id,
        "generation_model": model,
        "max_context_tokens": max_context_tokens,
        "context_encoding": context_encoding,
        "rollout_scheduler": ROLLOUT_SCHEDULER,
        "endpoint_concurrency": endpoint_concurrency,
        "configured_rollouts": pass_k,
        "rollout_count": len(rollouts),
        "format_valid_rollout_count": sum(row["format_valid"] for row in rollouts),
        "format_invalid_rollout_count": sum(not row["format_valid"] for row in rollouts),
        "generation_error_count": sum(bool(row.get("error")) for row in rollouts),
        "wall_seconds": time.time() - started,
        "rollouts": rollouts,
    }


def generate_samples_in_rollout_pool(
    endpoint_agents: dict[str, MultiTurnReactAgent],
    tasks: list[dict[str, Any]],
    model: str,
    pass_k: int,
    endpoint_concurrency: int,
    max_context_tokens: int,
    context_encoding: str,
) -> Iterator[dict[str, Any]]:
    """Run endpoint-local rolling rollout pools and yield atomically closed samples.

    Each sample remains deterministically bound to one endpoint.  Unlike the
    old sample-level executor, an endpoint slot is released as soon as one
    rollout finishes, so a rollout from the next assigned sample starts without
    waiting for the current sample's longest rollout.  A sample is yielded only
    after all of its Pass@K rollouts have completed.
    """
    if not tasks:
        return
    endpoint_ids = list(endpoint_agents)
    executors = {
        endpoint_id: ThreadPoolExecutor(max_workers=endpoint_concurrency)
        for endpoint_id in endpoint_ids
    }
    states: dict[int, dict[str, Any]] = {}
    future_to_sample: dict[Any, int] = {}
    try:
        for sample_index, task in enumerate(tasks):
            endpoint_id = endpoint_ids[sample_index % len(endpoint_ids)]
            states[sample_index] = {
                "task": task,
                "endpoint_id": endpoint_id,
                "rollouts": [],
            }
            executor = executors[endpoint_id]
            for rollout_index in range(pass_k):
                # The historical sample-local pool shared one mutable agent only
                # among rollouts of the same question.  Cross-sample overlap
                # requires a shallow per-rollout copy so fields such as
                # ``user_prompt`` cannot race between questions; tokenizer and
                # immutable endpoint configuration remain shared.
                rollout_agent = copy.copy(endpoint_agents[endpoint_id])
                future = executor.submit(
                    generate_rollout,
                    rollout_agent,
                    task,
                    model,
                    rollout_index,
                )
                future_to_sample[future] = sample_index

        for future in as_completed(future_to_sample):
            sample_index = future_to_sample[future]
            state = states[sample_index]
            state["rollouts"].append(future.result())
            if len(state["rollouts"]) == pass_k:
                yield build_sample_row(
                    state["task"],
                    model,
                    pass_k,
                    max_context_tokens,
                    context_encoding,
                    endpoint_concurrency,
                    state["endpoint_id"],
                    state["rollouts"],
                )
    finally:
        for executor in executors.values():
            executor.shutdown(wait=True, cancel_futures=False)


def load_existing(
    path: Path,
    protocol: str,
    model: str,
    max_context_tokens: int,
    context_encoding: str,
    endpoint_concurrency: int,
) -> dict[str, str]:
    existing: dict[str, str] = {}
    if not path.exists():
        return existing
    for row in load_jsonl_stable(path):
        item_id, question = row.get("item_id"), row.get("question")
        if not item_id or not question or item_id in existing:
            raise SystemExit(f"invalid resume ledger row: {item_id!r}")
        if row.get("sampling_protocol") != protocol:
            raise SystemExit(f"resume protocol mismatch for {item_id}")
        if row.get("generation_model") != model:
            raise SystemExit(f"resume model mismatch for {item_id}")
        if row.get("max_context_tokens") != max_context_tokens:
            raise SystemExit(f"resume context mismatch for {item_id}")
        if row.get("context_encoding", "hf_chat_template") != context_encoding:
            raise SystemExit(f"resume context encoding mismatch for {item_id}")
        if row.get("rollout_scheduler") != ROLLOUT_SCHEDULER:
            raise SystemExit(f"resume rollout scheduler mismatch for {item_id}")
        if row.get("endpoint_concurrency") != endpoint_concurrency:
            raise SystemExit(f"resume endpoint concurrency mismatch for {item_id}")
        existing[str(item_id)] = str(question)
    return existing


def write_summary(
    path: Path,
    rows: list[dict[str, Any]],
    expected_ids: set[str],
    pass_k: int,
    model: str,
    max_context_tokens: int,
    context_encoding: str,
    endpoint_concurrency: int,
) -> None:
    ids = [str(row.get("item_id")) for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != expected_ids:
        raise SystemExit("generation ledger does not close exactly over requested input IDs")
    if {row.get("sampling_protocol") for row in rows} != {f"pass@{pass_k}"}:
        raise SystemExit("mixed or wrong sampling protocols")
    if {row.get("generation_model") for row in rows} != {model}:
        raise SystemExit("generation ledger contains a mixed or wrong model identity")
    if {row.get("max_context_tokens") for row in rows} != {max_context_tokens}:
        raise SystemExit("generation ledger contains a mixed or wrong context limit")
    if {
        row.get("context_encoding", "hf_chat_template") for row in rows
    } != {context_encoding}:
        raise SystemExit("generation ledger contains a mixed or wrong context encoding")
    if {row.get("rollout_scheduler") for row in rows} != {ROLLOUT_SCHEDULER}:
        raise SystemExit("generation ledger contains a mixed or wrong rollout scheduler")
    if {row.get("endpoint_concurrency") for row in rows} != {endpoint_concurrency}:
        raise SystemExit("generation ledger contains mixed or wrong endpoint concurrency")
    total_rollouts = sum(int(row.get("rollout_count", 0)) for row in rows)
    expected_rollouts = len(rows) * pass_k
    endpoint_counts = Counter(str(row["generation_endpoint_id"]) for row in rows)
    valid = sum(int(row.get("format_valid_rollout_count", 0)) for row in rows)
    invalid = sum(int(row.get("format_invalid_rollout_count", 0)) for row in rows)
    errors = sum(int(row.get("generation_error_count", 0)) for row in rows)
    cardinality_ok = total_rollouts == expected_rollouts
    summary = {
        "status": "PASS" if cardinality_ok and not invalid and not errors else "COMPLETED_WITH_ATTRITION",
        "sampling_protocol": f"pass@{pass_k}",
        "generation_model": model,
        "max_context_tokens": max_context_tokens,
        "context_encoding": context_encoding,
        "rollout_scheduler": ROLLOUT_SCHEDULER,
        "input": len(expected_ids),
        "success": len(rows),
        "rejected": 0,
        "error": 0,
        "terminal": len(rows),
        "unique_terminal": len(set(ids)),
        "total_rollouts": total_rollouts,
        "expected_rollouts": expected_rollouts,
        "rollout_cardinality_ok": cardinality_ok,
        "format_valid_rollouts": valid,
        "format_invalid_rollouts": invalid,
        "generation_error_rollouts": errors,
        "generation_endpoints": dict(sorted(endpoint_counts.items())),
        "endpoint_assignment": "deterministic sample-to-endpoint binding; endpoint-local rolling rollout pool",
        "endpoint_concurrency": endpoint_concurrency,
        "search_top_k": int(os.getenv("SEARCH_TOP_K", "50")),
        "visit_backend": os.getenv("VISIT_BACKEND", "serper"),
    }
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.getenv("MODEL_NAME", "davinciSearcher-35B"))
    parser.add_argument("--model-path", default=model_path())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-file", required=True, type=Path)
    parser.add_argument("--summary-file", required=True, type=Path)
    parser.add_argument("--port", type=int, default=int(os.getenv("AGENT_PORT", "8000")))
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="legacy sample-level scheduler option; retained for CLI compatibility",
    )
    parser.add_argument("--pass-k", type=int, default=1)
    parser.add_argument("--endpoint-concurrency", type=int, default=int(os.getenv("ENDPOINT_CONCURRENCY", "4")))
    parser.add_argument("--agent-endpoint", action="append", default=[], metavar="ID=URL")
    parser.add_argument("--temperature", type=float, default=float(os.getenv("TEMPERATURE", "0.85")))
    parser.add_argument("--top-p", type=float, default=float(os.getenv("TOP_P", "0.95")))
    parser.add_argument("--top-k", type=int, default=int(os.getenv("TOP_K", "-1")))
    parser.add_argument("--presence-penalty", type=float, default=float(os.getenv("PRESENCE_PENALTY", "1.1")))
    parser.add_argument("--max-context-tokens", type=int, default=int(os.getenv("MAX_CONTEXT_TOKENS", "131072")))
    parser.add_argument(
        "--context-encoding",
        choices=("hf_chat_template", "deepseek_v4"),
        default="hf_chat_template",
    )
    parser.add_argument("--context-encoding-module", type=Path)
    parser.add_argument("--run-items", type=int, help="Process this many rows; default: all frozen rows")
    parser.add_argument("--expected-items", type=int, help="Freeze a prefix of this size; default: the whole dataset")
    args = parser.parse_args()
    args.model_path = str(Path(args.model_path).expanduser().resolve())
    # Retained for command-line compatibility with the previous sample-level
    # scheduler.  Rolling-pool capacity is now controlled solely by
    # --endpoint-concurrency per endpoint.
    if (
        args.pass_k < 1
        or args.endpoint_concurrency < 1
        or args.max_workers < 1
        or args.max_context_tokens < 1
    ):
        raise SystemExit(
            "pass-k, endpoint-concurrency, max-workers, and max-context-tokens must be positive"
        )
    if args.context_encoding == "deepseek_v4" and (
        args.context_encoding_module is None
        or not args.context_encoding_module.is_file()
    ):
        raise SystemExit(
            "deepseek_v4 context encoding requires --context-encoding-module "
            "to point to the endpoint's readable encoding_dsv4.py"
        )

    source_items = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.expected_items is None:
        args.expected_items = len(source_items)
    if args.run_items is None:
        args.run_items = args.expected_items
    if args.expected_items < 1:
        raise SystemExit("Input dataset must contain at least one row")
    if len(source_items) < args.expected_items:
        raise SystemExit(f"input must contain at least {args.expected_items} rows")
    items = []
    for source_index, source_item in enumerate(source_items[:args.expected_items]):
        item = copy.deepcopy(source_item)
        item_id = item.get("item_id", item.get("id"))
        if item_id is None or str(item_id).strip() == "":
            raise SystemExit(f"input row {source_index} lacks item_id/id")
        item["item_id"] = str(item_id)
        item.setdefault("answer", "")
        items.append(item)
    if len({item["item_id"] for item in items}) != args.expected_items:
        raise SystemExit("frozen input item IDs are not unique")
    if any(not isinstance(item.get("question"), str) or not item["question"].strip() for item in items):
        raise SystemExit("all input rows require a nonempty question string")
    if not 1 <= args.run_items <= len(items):
        raise SystemExit(f"run-items must be in [1, {len(items)}]")
    items = items[:args.run_items]

    if not args.agent_endpoint:
        args.agent_endpoint = ["agent=" + os.getenv("AGENT_API_BASE_URL", f"http://127.0.0.1:{args.port}/v1")]
    validate_runtime(args.model_path)
    ensure_run_manifest(args.output_file, run_configuration(args, kind="inference"))

    llm_cfg = {
        "model": args.model,
        "model_path": args.model_path,
        "max_context_tokens": args.max_context_tokens,
        "context_encoding": args.context_encoding,
        "context_encoding_module": args.context_encoding_module,
        "context_count_fail_closed": True,
        "generate_cfg": {
            "max_input_tokens": args.max_context_tokens,
            "max_retries": 10,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "presence_penalty": args.presence_penalty,
        },
    }
    base_agent = MultiTurnReactAgent(llm=llm_cfg, function_list=list(TOOL_MAP.keys()))
    endpoint_agents, _endpoint_slots = build_endpoint_agents(
        base_agent, args.agent_endpoint, os.getenv("AGENT_API_KEY", "EMPTY")
    )
    protocol = f"pass@{args.pass_k}"
    existing = load_existing(
        args.output_file,
        protocol,
        args.model,
        args.max_context_tokens,
        args.context_encoding,
        args.endpoint_concurrency,
    )
    tasks = []
    for item in items:
        item = copy.deepcopy(item)
        original_question = item["question"]
        item["question"] = original_question + APPENDED_TEXT
        if item["item_id"] in existing:
            if existing[item["item_id"]] != item["question"]:
                raise SystemExit(f"resume question mismatch for {item['item_id']}")
            continue
        tasks.append({"item": item, "planning_port": args.port, "base_dir": str(args.dataset.resolve().parent)})

    args.summary_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    for row in generate_samples_in_rollout_pool(
        endpoint_agents,
        tasks,
        args.model,
        args.pass_k,
        args.endpoint_concurrency,
        args.max_context_tokens,
        args.context_encoding,
    ):
        with args.output_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
        print(json.dumps({
            "event": "sample_complete", "item_id": row["item_id"],
            "endpoint": row["generation_endpoint_id"],
            "rollouts": row["rollout_count"],
            "format_valid": row["format_valid_rollout_count"],
        }, ensure_ascii=False), flush=True)
    rows = load_jsonl_stable(args.output_file)
    write_summary(
        args.summary_file,
        rows,
        {item["item_id"] for item in items},
        args.pass_k,
        args.model,
        args.max_context_tokens,
        args.context_encoding,
        args.endpoint_concurrency,
    )


if __name__ == "__main__":
    main()
