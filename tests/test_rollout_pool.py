#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
import unittest
from pathlib import Path


os.environ.setdefault("SERPER_KEY_ID", "test-key")
os.environ.setdefault("SEARCH_TOP_K", "50")
os.environ.setdefault("VISIT_BACKEND", "serper")
from inference import run_inference as runner


class RolloutPoolTests(unittest.TestCase):
    def test_next_sample_starts_before_longest_current_rollout_finishes(self):
        state = {"active": 0, "peak": 0}
        lock = threading.Lock()
        slow_started = threading.Event()
        next_sample_started = threading.Event()
        release_slow = threading.Event()

        def fake_generate(_agent, task, _model, rollout_index):
            started = time.time()
            item_id = task["item"]["item_id"]
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                if item_id == "a" and rollout_index == 0:
                    slow_started.set()
                    if not release_slow.wait(5):
                        raise AssertionError("test did not release the long rollout")
                else:
                    if item_id == "b":
                        next_sample_started.set()
                    time.sleep(0.01)
            finally:
                with lock:
                    state["active"] -= 1
            return {
                "rollout_index": rollout_index,
                "wall_seconds": time.time() - started,
                "format_valid": True,
                "outcome": "FORMAT_VALID",
                "error_reason": None,
                "messages": [],
                "prediction": "answer",
                "termination": "answer",
                "_pool_started_at": started,
            }

        tasks = [
            {"item": {"item_id": item_id, "question": item_id, "answer": item_id}}
            for item_id in ("a", "b")
        ]
        rows = []
        errors = []
        original = runner.generate_rollout
        runner.generate_rollout = fake_generate

        def consume():
            try:
                rows.extend(runner.generate_samples_in_rollout_pool(
                    {"ep0": object()},
                    tasks,
                    "model",
                    pass_k=8,
                    endpoint_concurrency=8,
                    max_context_tokens=204800,
                    context_encoding="deepseek_v4",
                ))
            except Exception as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        thread = threading.Thread(target=consume)
        try:
            thread.start()
            self.assertTrue(slow_started.wait(2))
            self.assertTrue(
                next_sample_started.wait(2),
                "an idle rollout slot did not admit the next sample",
            )
            self.assertFalse(release_slow.is_set())
            release_slow.set()
            thread.join(5)
        finally:
            release_slow.set()
            thread.join(5)
            runner.generate_rollout = original

        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(state["peak"], 8)
        self.assertEqual({row["item_id"] for row in rows}, {"a", "b"})
        for row in rows:
            self.assertEqual(row["generation_endpoint_id"], "ep0")
            self.assertEqual(row["endpoint_concurrency"], 8)
            self.assertEqual(row["context_encoding"], "deepseek_v4")
            self.assertEqual(row["rollout_scheduler"], runner.ROLLOUT_SCHEDULER)
            self.assertEqual(row["rollout_count"], 8)
            self.assertEqual(
                [rollout["rollout_index"] for rollout in row["rollouts"]],
                list(range(8)),
            )

    def test_deepseek_counter_attaches_tools_and_fails_closed(self):
        seen = {}

        class FakeTokenizer:
            @staticmethod
            def encode(text):
                return list(text)

        def encode_messages(messages, thinking_mode):
            seen["messages"] = messages
            seen["thinking_mode"] = thinking_mode
            return "encoded"

        agent = runner.MultiTurnReactAgent.__new__(runner.MultiTurnReactAgent)
        agent.tokenizer = FakeTokenizer()
        agent.context_encoding = "deepseek_v4"
        agent.context_count_fail_closed = True
        agent._context_encode_messages = encode_messages
        count = agent.count_tokens([{"role": "user", "content": "question"}])

        self.assertEqual(count, len("encoded"))
        self.assertEqual(seen["thinking_mode"], "thinking")
        self.assertEqual(seen["messages"][0]["role"], "system")
        self.assertTrue(seen["messages"][0]["tools"])

        def broken_encoder(_messages, thinking_mode):
            raise ValueError(thinking_mode)

        agent._context_encode_messages = broken_encoder
        with self.assertRaisesRegex(RuntimeError, "context token counting failed"):
            agent.count_tokens([{"role": "user", "content": "question"}])


if __name__ == "__main__":
    unittest.main()
