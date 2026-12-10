#!/usr/bin/env python3
"""Agents-A1 BrowseComp evaluation protocols.

Each generation attempt is first checked for a nonempty ``<answer>`` payload.  If
present, an independent judge emits five structured votes. In retry mode, only
an explicit answer (correct or incorrect) terminates an item and
``NO_CLEAR_ANSWER`` consumes one fresh retry. In pass mode, exactly k independent
rollouts are retained and an item succeeds if any rollout is judged correct. The
``pass@3`` runs exactly three independent trajectories without replacement or
generation retry. ``pass@3+retry@5`` nests three independent retry@5 slots:
Pass@3 is the fraction of questions with at least one correct slot, while Avg@3
is the fraction of correct slots among all three slots.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI


from inference.config import (model_path, validate_runtime, ensure_run_manifest, run_configuration)

from inference.common import (
    APPENDED_TEXT,
    MultiTurnReactAgent,
    TOOL_MAP,
    format_discard_reason,
    has_format_valid_answer,
    load_jsonl_stable,
    serialize_messages,
)
LABEL_CORRECT = "CORRECT_EXPLICIT"
LABEL_INCORRECT = "INCORRECT_EXPLICIT"
LABEL_NO_CLEAR = "NO_CLEAR_ANSWER"
LABELS = (LABEL_CORRECT, LABEL_INCORRECT, LABEL_NO_CLEAR)
# An ambiguity involving no clear answer must not silently suppress a retry.
TIE_BREAK_ORDER = (LABEL_NO_CLEAR, LABEL_INCORRECT, LABEL_CORRECT)

JUDGE_PROMPT = """You are an evaluation assistant. Classify the model response to the
question using the gold answer. Return exactly one label and an extracted answer.

Labels:
- CORRECT_EXPLICIT: the response gives a definite answer to the question, and it
  is semantically equivalent to the gold answer. Minor wording, formatting,
  obvious abbreviations, or uncertainty wording are allowed only when a single
  definite answer is still stated and it does not contradict the gold answer.
- INCORRECT_EXPLICIT: the response gives a definite answer, but that answer is
  wrong, incomplete for a multi-part question, internally inconsistent, or
  contradicts the gold answer.
- NO_CLEAR_ANSWER: the response does not provide one definite answer. Use this
  for refusals, inability claims, vague/conditional statements, unanswered
  discussion, restating the question, multiple unresolved alternatives, or an
  absent final answer. For example, \"Unable to determine the specific time of
  death from available sources\" is NO_CLEAR_ANSWER.

Question: {question}
Gold answer: {gold}
Model response: {prediction}

Do not solve the question from outside knowledge. Judge only whether the model
response itself contains a definite answer and whether that answer matches gold.
"""

JUDGE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "browsecomp_explicit_answer_judgement",
        "schema": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": list(LABELS)},
                "extracted_answer": {"type": "string"},
                "reasoning": {"type": "string"},
            },
            "required": ["label", "extracted_answer", "reasoning"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}


def choose_label(votes: list[dict[str, Any]]) -> tuple[str, list[str], dict[str, int]]:
    counts = Counter(str(vote["label"]) for vote in votes)
    highest = max(counts.values())
    tied = [label for label in TIE_BREAK_ORDER if counts.get(label, 0) == highest]
    return tied[0], tied, {label: counts.get(label, 0) for label in LABELS}


class JudgeAllVotesFailed(RuntimeError):
    """Raised only when none of the five requested Judge vote slots succeeds."""

    def __init__(self, ledger: dict[str, Any]):
        super().__init__("all five Judge vote slots failed")
        self.ledger = ledger


class SelfConsistentJudge:
    """Thread-safe SC@5 classifier with bounded per-slot request attempts."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        concurrency: int,
        max_request_attempts: int,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        if max_request_attempts != 3:
            raise ValueError("Judge vote request budget is frozen at exactly 3 attempts")
        self.max_request_attempts = max_request_attempts
        self.semaphore = threading.BoundedSemaphore(concurrency)
        self.local = threading.local()

    def _client(self) -> OpenAI:
        if not hasattr(self.local, "client"):
            self.local.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self.local.client

    def _one_vote(self, question: str, gold: str, prediction: str, vote_index: int) -> dict[str, Any]:
        prompt = JUDGE_PROMPT.format(question=question, gold=gold, prediction=prediction)
        failed_requests: list[dict[str, Any]] = []
        for request_index in range(self.max_request_attempts):
            started = time.time()
            raw = ""
            try:
                with self.semaphore:
                    response = self._client().chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        response_format=JUDGE_RESPONSE_FORMAT,
                        temperature=0.8,
                        max_completion_tokens=1024,
                        timeout=120.0,
                    )
                raw = response.choices[0].message.content or ""
                parsed = json.loads(raw)
                if parsed.get("label") not in LABELS:
                    raise ValueError(f"invalid label: {parsed.get('label')!r}")
                return {
                    "vote_index": vote_index,
                    "label": parsed["label"],
                    "extracted_answer": str(parsed.get("extracted_answer") or ""),
                    "reasoning": str(parsed.get("reasoning") or ""),
                    "raw": raw,
                    "request_attempt_count": request_index + 1,
                    "request_retry_count": request_index,
                    "failed_requests": failed_requests,
                    "wall_seconds": time.time() - started,
                    "status": "success",
                }
            except Exception as exc:  # API/parse failure: retry this same vote slot only.
                failed_requests.append({
                    "request_index": request_index,
                    "error": f"{type(exc).__name__}: {exc}",
                    "raw": raw,
                    "wall_seconds": time.time() - started,
                })
                if request_index + 1 < self.max_request_attempts:
                    time.sleep(min(2 ** request_index, 8))
        return {
            "vote_index": vote_index,
            "status": "failed",
            "request_attempt_count": self.max_request_attempts,
            "request_retry_count": self.max_request_attempts - 1,
            "failed_requests": failed_requests,
            "error": " | ".join(row["error"] for row in failed_requests),
        }

    def classify(self, question: str, gold: str, prediction: str) -> dict[str, Any]:
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(self._one_vote, question, gold, prediction, i) for i in range(5)]
            vote_slots = [future.result() for future in futures]
        vote_slots.sort(key=lambda row: int(row["vote_index"]))
        votes = [row for row in vote_slots if row["status"] == "success"]
        failed_votes = [row for row in vote_slots if row["status"] == "failed"]
        ledger = {
            "protocol": "explicit-answer-classifier-sc5-partial-v2",
            "model": self.model,
            "base_url": self.base_url,
            "temperature": 0.8,
            "vote_slots_requested": 5,
            "successful_vote_count": len(votes),
            "failed_vote_count": len(failed_votes),
            "votes": votes,
            "failed_votes": failed_votes,
            "request_attempt_count": sum(int(row["request_attempt_count"]) for row in vote_slots),
            "request_retry_count": sum(int(row["request_retry_count"]) for row in vote_slots),
        }
        if not votes:
            ledger.update({
                "vote_counts": {label: 0 for label in LABELS},
                "tied_top_labels": [],
                "selected_label": None,
                "error": "all_five_vote_slots_failed",
            })
            raise JudgeAllVotesFailed(ledger)
        selected, tied, counts = choose_label(votes)
        ledger.update({
            "vote_counts": counts,
            "tied_top_labels": tied,
            "selected_label": selected,
        })
        return ledger


def generate_attempt(
    agent: MultiTurnReactAgent,
    task: dict[str, Any],
    model: str,
    attempt_index: int,
    judge: SelfConsistentJudge,
) -> dict[str, Any]:
    """Generate and judge one independent trajectory without selection policy."""
    started = time.time()
    try:
        result = agent._run(copy.deepcopy(task), model)
        result["messages"] = serialize_messages(result.get("messages") or [])
    except Exception as exc:  # one row is normal funnel attrition
        traceback.print_exc()
        result = {
            "question": task["item"]["question"], "answer": task["item"].get("answer", ""),
            "messages": [], "prediction": "", "termination": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    attempt = copy.deepcopy(result)
    attempt.update({"attempt_index": attempt_index, "wall_seconds": time.time() - started})
    if not has_format_valid_answer(result):
        attempt.update({
            "accepted": False,
            "outcome": "FORMAT_INVALID",
            "discard_reason": format_discard_reason(result),
            "judge": None,
        })
        return attempt
    try:
        judgement = judge.classify(
            task["judge_question"], task["item"]["answer"], str(result["prediction"]).strip()
        )
    except JudgeAllVotesFailed as exc:
        attempt.update({
            "accepted": False,
            "outcome": "JUDGE_ERROR",
            "discard_reason": "judge_all_five_votes_failed",
            "judge": exc.ledger,
        })
        return attempt
    except Exception as exc:
        attempt.update({
            "accepted": False,
            "outcome": "JUDGE_ERROR",
            "discard_reason": "judge_sc5_error",
            "judge": {"error": f"{type(exc).__name__}: {exc}"},
        })
        return attempt
    label = judgement["selected_label"]
    attempt.update({
        "judge": judgement,
        "judge_label": label,
        "outcome": label,
        "accepted": label in {LABEL_CORRECT, LABEL_INCORRECT},
        "discard_reason": "judge_no_clear_answer" if label == LABEL_NO_CLEAR else None,
    })
    return attempt


def finalize_row(
    task: dict[str, Any],
    attempts: list[dict[str, Any]],
    selected: dict[str, Any],
    protocol: str,
    configured_rollouts: int,
) -> dict[str, Any]:
    final = copy.deepcopy(selected)
    labels = Counter(str(a.get("judge_label") or a.get("outcome")) for a in attempts)
    final.update({
        "item_id": task["item"]["item_id"],
        "evaluation_protocol": protocol,
        "configured_rollouts": configured_rollouts,
        "attempt_count": len(attempts),
        "rollout_count": len(attempts),
        "format_failure_count": labels["FORMAT_INVALID"],
        "no_clear_answer_count": labels[LABEL_NO_CLEAR],
        "explicit_correct_rollout_count": labels[LABEL_CORRECT],
        "explicit_incorrect_rollout_count": labels[LABEL_INCORRECT],
        "format_retry_count": sum(a.get("retry_trigger") == "format" for a in attempts),
        "judge_retry_count": sum(a.get("retry_trigger") == "judge" for a in attempts),
        "judge_error_count": labels["JUDGE_ERROR"],
        "judge_successful_vote_count": sum(
            int((a.get("judge") or {}).get("successful_vote_count", 0)) for a in attempts
        ),
        "judge_failed_vote_count": sum(
            int((a.get("judge") or {}).get("failed_vote_count", 0)) for a in attempts
        ),
        "judge_request_attempt_count": sum(
            int((a.get("judge") or {}).get("request_attempt_count", 0)) for a in attempts
        ),
        "judge_request_retry_count": sum(
            int((a.get("judge") or {}).get("request_retry_count", 0)) for a in attempts
        ),
        "selected_attempt_index": (
            selected.get("attempt_index")
            if protocol.startswith("pass@") or selected.get("accepted")
            else None
        ),
        "terminal_judge_label": selected.get("judge_label"),
        "final_attempt_judge_label": attempts[-1].get("judge_label"),
        "pass_hits": labels[LABEL_CORRECT],
        "pass_at_k_success": labels[LABEL_CORRECT] > 0,
        "attempts": attempts,
    })
    return final


def run_one_retry(
    agent: MultiTurnReactAgent,
    task: dict[str, Any],
    model: str,
    max_retries: int,
    judge: SelfConsistentJudge,
) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for attempt_index in range(max_retries + 1):
        attempt = generate_attempt(agent, task, model, attempt_index, judge)
        if attempt["outcome"] == "FORMAT_INVALID":
            attempt["retry_trigger"] = "format"
            attempts.append(attempt)
            continue
        if attempt["outcome"] == "JUDGE_ERROR":
            # Do not resample a generation because judge infrastructure is unavailable.
            attempt["retry_trigger"] = "judge_error"
            attempts.append(attempt)
            selected = attempt
            break
        if attempt["outcome"] == LABEL_NO_CLEAR:
            attempt["retry_trigger"] = "judge"
            attempts.append(attempt)
            continue
        attempt["retry_trigger"] = None
        attempts.append(attempt)
        selected = attempt
        break
    if selected is None:
        selected = copy.deepcopy(attempts[-1])
        selected["prediction"] = ""
        selected["termination"] = "retry_exhausted"
        selected["error"] = "No terminal explicit answer after initial attempt plus configured fresh retries"
        selected["judge_label"] = None
    return finalize_row(task, attempts, selected, "retry@5", max_retries + 1)


def run_one_pass_retry(
    agent: MultiTurnReactAgent,
    task: dict[str, Any],
    model: str,
    max_retries: int,
    pass_k: int,
    judge: SelfConsistentJudge,
    rollout_workers: int = 1,
) -> dict[str, Any]:
    """Run ``pass_k`` independent retry slots and retain every attempt ledger."""
    all_attempts: list[dict[str, Any]] = []
    retry_rollouts: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None

    if rollout_workers == 1:
        slots = [
            run_one_retry(agent, task, model, max_retries, judge)
            for _ in range(pass_k)
        ]
    else:
        with ThreadPoolExecutor(max_workers=min(pass_k, rollout_workers)) as executor:
            futures = [
                executor.submit(run_one_retry, agent, task, model, max_retries, judge)
                for _ in range(pass_k)
            ]
            # Preserve rollout lineage in submission order, independent of completion order.
            slots = [future.result() for future in futures]

    for rollout_index, slot in enumerate(slots):
        slot_attempts = copy.deepcopy(slot["attempts"])
        global_indices: list[int] = []
        for attempt in slot_attempts:
            attempt["retry_rollout_index"] = rollout_index
            attempt["retry_attempt_index"] = attempt.pop("attempt_index")
            attempt["attempt_index"] = len(all_attempts)
            global_indices.append(attempt["attempt_index"])
            all_attempts.append(attempt)

        slot_label = slot.get("terminal_judge_label")
        slot_selected_local = slot.get("selected_attempt_index")
        slot_selected_global = (
            global_indices[int(slot_selected_local)]
            if slot_selected_local is not None else None
        )
        retry_rollouts.append({
            "retry_rollout_index": rollout_index,
            "configured_max_retries": max_retries,
            "configured_max_attempts": max_retries + 1,
            "attempt_indices": global_indices,
            "attempt_count": len(slot_attempts),
            "selected_attempt_index": slot_selected_global,
            "terminal_judge_label": slot_label,
            "correct": slot_label == LABEL_CORRECT,
            "retry_exhausted": slot.get("termination") == "retry_exhausted",
        })
        if selected is None and slot_label == LABEL_CORRECT:
            selected = copy.deepcopy(all_attempts[slot_selected_global])

    if selected is None:
        terminal_slot = next(
            (row for row in retry_rollouts if row["terminal_judge_label"] == LABEL_INCORRECT),
            None,
        )
        if terminal_slot is None:
            terminal_slot = next(
                (row for row in retry_rollouts if row["terminal_judge_label"] == LABEL_NO_CLEAR),
                retry_rollouts[0],
            )
        selected_index = terminal_slot["selected_attempt_index"]
        if selected_index is None:
            selected_index = terminal_slot["attempt_indices"][-1]
        selected = copy.deepcopy(all_attempts[selected_index])

    row = finalize_row(
        task, all_attempts, selected, f"pass@{pass_k}+retry@{max_retries}", pass_k
    )
    # In the nested protocol, a rollout is one terminal retry slot, not one
    # low-level generation attempt.
    row.update({
        "rollout_count": pass_k,
        "generation_attempt_count": len(all_attempts),
        "explicit_correct_rollout_count": sum(slot["correct"] for slot in retry_rollouts),
        "explicit_incorrect_rollout_count": sum(
            slot["terminal_judge_label"] == LABEL_INCORRECT for slot in retry_rollouts
        ),
        "pass_hits": sum(slot["correct"] for slot in retry_rollouts),
        "pass_at_k_success": any(slot["correct"] for slot in retry_rollouts),
        "retry_rollouts": retry_rollouts,
    })
    return row


def run_one_pass(
    agent: MultiTurnReactAgent,
    task: dict[str, Any],
    model: str,
    pass_k: int,
    judge: SelfConsistentJudge,
    rollout_workers: int = 1,
) -> dict[str, Any]:
    """Run exactly k independent trajectories; malformed samples are not replaced."""
    if rollout_workers == 1:
        attempts = [generate_attempt(agent, task, model, i, judge) for i in range(pass_k)]
    else:
        with ThreadPoolExecutor(max_workers=min(pass_k, rollout_workers)) as executor:
            futures = [
                executor.submit(generate_attempt, agent, task, model, i, judge)
                for i in range(pass_k)
            ]
            attempts = [future.result() for future in futures]
    for attempt in attempts:
        attempt["retry_trigger"] = None
    selected = next((a for a in attempts if a.get("judge_label") == LABEL_CORRECT), None)
    if selected is None:
        selected = next((a for a in attempts if a.get("judge_label") == LABEL_INCORRECT), None)
    if selected is None:
        selected = next((a for a in attempts if a.get("judge_label") == LABEL_NO_CLEAR), attempts[0])
    return finalize_row(task, attempts, selected, f"pass@{pass_k}", pass_k)


def run_one(
    agent: MultiTurnReactAgent,
    task: dict[str, Any],
    model: str,
    max_retries: int,
    judge: SelfConsistentJudge,
    evaluation_protocol: str = "retry@5",
    pass_k: int = 5,
    rollout_workers: int = 1,
) -> dict[str, Any]:
    if evaluation_protocol == "retry@5":
        return run_one_retry(agent, task, model, max_retries, judge)
    if evaluation_protocol in {"pass@1", "pass@3", "pass@5", "pass@8"}:
        return run_one_pass(agent, task, model, pass_k, judge, rollout_workers)
    if evaluation_protocol == "pass@3+retry@5":
        return run_one_pass_retry(
            agent, task, model, max_retries, pass_k, judge, rollout_workers
        )
    raise ValueError(f"unsupported evaluation protocol: {evaluation_protocol}")


def load_existing(path: Path, evaluation_protocol: str) -> dict[str, str]:
    existing: dict[str, str] = {}
    if not path.exists():
        return existing
    for row in load_jsonl_stable(path):
        item_id, question = row.get("item_id"), row.get("question")
        if not item_id or not question or item_id in existing:
            raise SystemExit(f"invalid resume ledger row: {item_id!r}")
        row_protocol = str(row.get("evaluation_protocol") or "retry@5")
        if row_protocol != evaluation_protocol:
            raise SystemExit(
                f"resume protocol mismatch for {item_id}: {row_protocol} != {evaluation_protocol}"
            )
        existing[str(item_id)] = str(question)
    return existing


def write_summary(
    path: Path,
    rows: list[dict[str, Any]],
    expected_ids: set[str],
    evaluation_protocol: str,
    pass_k: int,
) -> None:
    ids = [str(row.get("item_id")) for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != expected_ids:
        raise SystemExit("terminal ledger does not close exactly over requested input IDs")
    labels = Counter(str(row.get("terminal_judge_label") or "NO_TERMINAL_LABEL") for row in rows)
    protocols = {str(row.get("evaluation_protocol") or "retry@5") for row in rows}
    if protocols != {evaluation_protocol}:
        raise SystemExit(f"mixed or wrong evaluation protocols in terminal ledger: {sorted(protocols)}")
    total_rollouts = sum(int(row.get("rollout_count", row.get("attempt_count", 0))) for row in rows)
    correct_rollouts = sum(
        int(row.get("explicit_correct_rollout_count", row.get("terminal_judge_label") == LABEL_CORRECT))
        for row in rows
    )
    incorrect_rollouts = sum(int(row.get("explicit_incorrect_rollout_count", 0)) for row in rows)
    pass_successes = sum(
        bool(row.get("pass_at_k_success", row.get("terminal_judge_label") == LABEL_CORRECT))
        for row in rows
    )
    pass_protocol = evaluation_protocol.startswith("pass@")
    expected_rollouts = len(rows) * pass_k if pass_protocol else None
    rollout_cardinality_ok = expected_rollouts is None or total_rollouts == expected_rollouts
    format_failure_count = sum(int(row.get("format_failure_count", 0)) for row in rows)
    judge_error_count = sum(int(row["judge_error_count"]) for row in rows)
    judge_failed_vote_count = sum(int(row.get("judge_failed_vote_count", 0)) for row in rows)
    completed_with_attrition = bool(
        labels.get("NO_TERMINAL_LABEL")
        or not rollout_cardinality_ok
        or format_failure_count
        or judge_error_count
        or judge_failed_vote_count
    )
    summary = {
        "status": "COMPLETED_WITH_ATTRITION" if completed_with_attrition else "PASS",
        "evaluation_protocol": evaluation_protocol,
        "search_backend": os.getenv("SEARCH_BACKEND", "serper").strip().lower(),
        "search_top_k": int(os.getenv("SEARCH_TOP_K", "50")),
        "search_request_modes": dict(Counter(
            str(row.get("search_request_mode") or "legacy_paginated_unspecified") for row in rows
        )),
        "search_fallback_pages": int(os.getenv("SEARCH_FALLBACK_PAGES", "1")),
        "search_connect_timeout_s": float(os.getenv("SEARCH_CONNECT_TIMEOUT", "10")),
        "search_read_timeout_s": float(os.getenv("SEARCH_READ_TIMEOUT", "30")),
        "visit_backend": os.getenv("VISIT_BACKEND", "serper").strip().lower(),
        "input": len(expected_ids), "terminal": len(rows), "unique_terminal": len(set(ids)),
        "explicit_correct": labels[LABEL_CORRECT], "explicit_incorrect": labels[LABEL_INCORRECT],
        "terminal_no_clear": labels[LABEL_NO_CLEAR],
        "no_terminal_label": labels["NO_TERMINAL_LABEL"],
        "total_rollouts": total_rollouts,
        "expected_rollouts": expected_rollouts,
        "rollout_cardinality_ok": rollout_cardinality_ok,
        "correct_rollouts": correct_rollouts,
        "incorrect_rollouts": incorrect_rollouts,
        "rollout_correct_rate": correct_rollouts / total_rollouts if total_rollouts else 0.0,
        "average_pass_at_1": (
            correct_rollouts / total_rollouts if pass_protocol and total_rollouts else None
        ),
        f"avg_at_{pass_k}": (
            correct_rollouts / expected_rollouts if pass_protocol and expected_rollouts else None
        ),
        f"pass_at_{pass_k if pass_protocol else 1}": pass_successes / len(rows),
        "pass_successes": pass_successes,
        "format_retry_count": sum(int(row["format_retry_count"]) for row in rows),
        "format_failure_count": format_failure_count,
        "judge_retry_count": sum(int(row["judge_retry_count"]) for row in rows),
        "no_clear_answer_count": sum(int(row.get("no_clear_answer_count", 0)) for row in rows),
        "judge_error_count": judge_error_count,
        "judge_successful_vote_count": sum(int(row.get("judge_successful_vote_count", 0)) for row in rows),
        "judge_failed_vote_count": judge_failed_vote_count,
        "judge_request_attempt_count": sum(int(row.get("judge_request_attempt_count", 0)) for row in rows),
        "judge_request_retry_count": sum(int(row["judge_request_retry_count"]) for row in rows),
        "scoring": (
            f"any CORRECT_EXPLICIT among exactly {pass_k} independent rollouts / fixed input denominator"
            if pass_protocol
            else "terminal CORRECT_EXPLICIT / fixed input denominator"
        ),
        "accuracy": pass_successes / len(rows),
    }
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.getenv("MODEL_NAME", "davinciSearcher-35B")); parser.add_argument("--model-path", default=model_path())
    parser.add_argument("--dataset", required=True, type=Path); parser.add_argument("--output-file", required=True, type=Path)
    parser.add_argument("--summary-file", required=True, type=Path); parser.add_argument("--port", type=int, default=int(os.getenv("AGENT_PORT", "8000")))
    parser.add_argument("--max-workers", type=int, default=int(os.getenv("MAX_WORKERS", "4")))
    parser.add_argument("--rollout-workers", type=int, default=int(os.getenv("ROLLOUT_WORKERS", "1")))
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument(
        "--evaluation-protocol",
        choices=("pass@1", "retry@5", "pass@3", "pass@5", "pass@8", "pass@3+retry@5"),
        default="pass@1",
    )
    parser.add_argument("--pass-k", type=int, help="Inferred from --evaluation-protocol")
    parser.add_argument("--judge-workers", type=int, default=10)
    parser.add_argument("--judge-max-request-attempts", type=int, choices=(3,), default=3)
    parser.add_argument("--temperature", type=float, default=float(os.getenv("TEMPERATURE", "0.85"))); parser.add_argument("--top-p", type=float, default=float(os.getenv("TOP_P", "0.95")))
    parser.add_argument("--top-k", type=int, default=int(os.getenv("TOP_K", "-1"))); parser.add_argument("--presence-penalty", type=float, default=float(os.getenv("PRESENCE_PENALTY", "1.1")))
    parser.add_argument("--max-context-tokens", type=int, default=int(os.getenv("MAX_CONTEXT_TOKENS", "131072")))
    parser.add_argument("--run-items", type=int, help="Process this many rows; default: all frozen rows")
    parser.add_argument(
        "--expected-items",
        type=int,
        default=None,
        help="Freeze a prefix of this size; default: the whole dataset",
    )
    args = parser.parse_args()
    args.model_path = str(Path(args.model_path).expanduser().resolve())
    if args.max_workers < 1 or args.rollout_workers < 1 or args.max_context_tokens < 1:
        raise SystemExit(
            "--max-workers, --rollout-workers, and --max-context-tokens must be positive"
        )
    if "retry@5" in args.evaluation_protocol and args.max_retries != 5:
        raise SystemExit("retry@5 requires --max-retries 5")
    expected_pass_k = {
        "pass@1": 1,
        "pass@3": 3,
        "pass@3+retry@5": 3,
        "pass@8": 8,
    }.get(args.evaluation_protocol, 5)
    if args.pass_k is None:
        args.pass_k = expected_pass_k
    if args.pass_k != expected_pass_k:
        raise SystemExit(
            f"{args.evaluation_protocol} requires --pass-k {expected_pass_k}"
        )
    judge_key, judge_base, judge_model = (os.getenv(x, "").strip() for x in ("JUDGE_API_KEY", "JUDGE_API_BASE", "JUDGE_MODEL_NAME"))
    if not judge_key or not judge_base or not judge_model:
        raise SystemExit("JUDGE_API_KEY, JUDGE_API_BASE, and JUDGE_MODEL_NAME must be set")
    source_items = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.expected_items is None:
        args.expected_items = len(source_items)
    if args.run_items is None:
        args.run_items = args.expected_items
    if args.expected_items < 1:
        raise SystemExit("--expected-items must be positive")
    if len(source_items) < args.expected_items:
        raise SystemExit(
            f"formal input source must contain at least {args.expected_items} rows"
        )
    items = []
    for source_index, source_item in enumerate(source_items[:args.expected_items]):
        item = copy.deepcopy(source_item)
        item_id = item.get("item_id", item.get("id"))
        if item_id is None or str(item_id).strip() == "":
            raise SystemExit(f"input row {source_index} lacks item_id/id")
        item["item_id"] = str(item_id)
        items.append(item)
    if len({x["item_id"] for x in items}) != args.expected_items:
        raise SystemExit(
            "the deterministic input subset must have "
            f"{args.expected_items} unique item_ids"
        )
    if any(not x.get("question") or not x.get("answer") for x in items):
        raise SystemExit("all input items require nonempty question and gold answer")
    if not 1 <= args.run_items <= len(items):
        raise SystemExit(f"--run-items must be in [1, {args.expected_items}]")
    items = items[:args.run_items]
    validate_runtime(args.model_path, judge=True)
    ensure_run_manifest(args.output_file, run_configuration(args, kind="evaluation"))
    args.summary_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing(args.output_file, args.evaluation_protocol)
    llm_cfg = {
        "model": args.model,
        "model_path": args.model_path,
        "max_context_tokens": args.max_context_tokens,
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
    agent = MultiTurnReactAgent(llm=llm_cfg, function_list=list(TOOL_MAP.keys()))
    judge = SelfConsistentJudge(
        model=judge_model,
        base_url=judge_base,
        api_key=judge_key,
        concurrency=args.judge_workers,
        max_request_attempts=args.judge_max_request_attempts,
    )
    tasks = []
    for item in items:
        item = copy.deepcopy(item); judge_question = item["question"]
        question = judge_question + APPENDED_TEXT
        if item["item_id"] in existing:
            if existing[item["item_id"]] != question: raise SystemExit(f"resume question mismatch for {item['item_id']}")
            continue
        item["question"] = question
        tasks.append({"item": item, "judge_question": judge_question, "planning_port": args.port, "base_dir": str(args.dataset.resolve().parent)})
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = [
            executor.submit(
                run_one, copy.copy(agent), task, args.model, args.max_retries, judge,
                args.evaluation_protocol, args.pass_k, args.rollout_workers,
            )
            for task in tasks
        ]
        for future in as_completed(futures):
            row = future.result()
            row["generation_model"] = args.model
            row["search_request_mode"] = os.getenv(
                "SEARCH_REQUEST_MODE", "serper_num_with_bounded_fallback"
            )
            row["search_fallback_pages"] = int(os.getenv("SEARCH_FALLBACK_PAGES", "1"))
            row["search_connect_timeout_s"] = float(
                os.getenv("SEARCH_CONNECT_TIMEOUT", "10")
            )
            row["search_read_timeout_s"] = float(
                os.getenv("SEARCH_READ_TIMEOUT", "30")
            )
            with lock, args.output_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n"); handle.flush()
            print(json.dumps({"event": "row_complete", "item_id": row["item_id"], "protocol": row["evaluation_protocol"], "attempt_count": row["attempt_count"], "pass_hits": row["pass_hits"], "format_retries": row["format_retry_count"], "judge_retries": row["judge_retry_count"], "label": row["terminal_judge_label"]}, ensure_ascii=False), flush=True)
    rows = load_jsonl_stable(args.output_file)
    write_summary(
        args.summary_file, rows, {str(item["item_id"]) for item in items},
        args.evaluation_protocol, args.pass_k,
    )


if __name__ == "__main__":
    main()
