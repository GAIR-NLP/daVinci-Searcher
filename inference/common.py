#!/usr/bin/env python3
"""Shared, default-preserving helpers for Agents-A1 generation and evaluation."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from queue import Queue
from typing import Any


from .agent import MultiTurnReactAgent, TOOL_MAP, _extract_reasoning


APPENDED_TEXT = "\n\nPut your reasoning content inside <think></think>. When you have gathered sufficient information and are ready to provide the definitive response, you must enclose the entire final answer within <answer></answer> tags."
VALID_TERMINATIONS = {"answer", "generate an answer as token limit reached"}
INVALID_PREDICTIONS = {"", "No answer found.", "No answer found after 2h30mins", "[Failed]"}


def serialize_messages(messages: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, dict):
            serialized.append(msg)
            continue
        field, reasoning = _extract_reasoning(msg)
        entry: dict[str, Any] = {"role": msg.role, "content": (msg.content or "").strip()}
        if reasoning:
            entry[field] = reasoning
        tool_calls = getattr(msg, "tool_calls", None)
        entry["tool_calls"] = [
            {
                "type": getattr(tc, "type", "function"),
                "id": tc.id,
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in tool_calls
        ] if tool_calls else None
        serialized.append(entry)
    return serialized


def has_format_valid_answer(result: dict[str, Any]) -> bool:
    prediction = str(result.get("prediction") or "").strip()
    if result.get("termination") not in VALID_TERMINATIONS or prediction in INVALID_PREDICTIONS:
        return False
    for message in reversed(result.get("messages") or []):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = str(message.get("content") or "")
        if "<answer>" in content and "</answer>" in content:
            return bool(content.rsplit("<answer>", 1)[-1].split("</answer>", 1)[0].strip())
    return False


def format_discard_reason(result: dict[str, Any]) -> str:
    termination = str(result.get("termination") or "")
    if termination == "exceed available llm calls":
        return "max_calls"
    if termination.startswith("format error"):
        return "context_format"
    if termination == "timeout":
        return "timeout"
    if result.get("error"):
        return "transport_or_runtime"
    return "missing_or_empty_answer_tag"


def load_jsonl_stable(path: Path, attempts: int = 4, delay_seconds: float = 2.0) -> list[dict[str, Any]]:
    """Read append-only JSONL while tolerating a transient shared-FS half-line."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        rows: list[dict[str, Any]] = []
        try:
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"malformed JSONL at {path}:{line_number}: {exc}") from exc
            return rows
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(delay_seconds)
    raise SystemExit(f"failed to read stable JSONL ledger after {attempts} attempts: {last_error}")


def build_endpoint_agents(
    base_agent: MultiTurnReactAgent,
    endpoint_specs: list[str],
    api_key: str,
) -> tuple[dict[str, MultiTurnReactAgent], Queue[str]]:
    agents: dict[str, MultiTurnReactAgent] = {}
    available: Queue[str] = Queue()
    for spec in endpoint_specs:
        endpoint_id, separator, endpoint_url = spec.partition("=")
        endpoint_id, endpoint_url = endpoint_id.strip(), endpoint_url.strip().rstrip("/")
        if not separator or not endpoint_id or not endpoint_url:
            raise SystemExit(f"invalid endpoint {spec!r}; expected ID=URL")
        if endpoint_id in agents:
            raise SystemExit(f"duplicate endpoint ID: {endpoint_id}")
        agent = copy.copy(base_agent)
        agent.api_base_url = endpoint_url
        agent.api_key = api_key
        agents[endpoint_id] = agent
        available.put(endpoint_id)
    if not agents:
        raise SystemExit("at least one endpoint is required")
    return agents, available
