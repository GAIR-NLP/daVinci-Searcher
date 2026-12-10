#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import copy
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


os.environ.setdefault("SERPER_KEY_ID", "test-key")
os.environ.setdefault("SEARCH_TOP_K", "50")
os.environ.setdefault("VISIT_BACKEND", "serper")
from eval import run_evaluation as runner
from inference import agent as agent_module


def result(prediction: str, *, formatted: bool = True) -> dict:
    content = f"<answer>{prediction}</answer>" if formatted else prediction
    return {
        "question": "Q", "answer": "gold", "prediction": prediction,
        "termination": "answer" if formatted else "answer not found",
        "messages": [{"role": "assistant", "content": content}],
    }


class FakeAgent:
    def __init__(self, rows: list[dict]):
        self.rows = iter(rows)
        self.calls = 0

    def _run(self, _task, _model):
        self.calls += 1
        return next(self.rows)


class FakeJudge:
    def classify(self, _question, _gold, prediction):
        if prediction == "judge-error":
            raise runner.JudgeAllVotesFailed({
                "selected_label": None,
                "successful_vote_count": 0,
                "failed_vote_count": 5,
                "request_attempt_count": 15,
                "request_retry_count": 10,
                "votes": [],
                "failed_votes": [],
                "error": "all_five_vote_slots_failed",
            })
        labels = {
            "correct": runner.LABEL_CORRECT,
            "wrong": runner.LABEL_INCORRECT,
            "unclear": runner.LABEL_NO_CLEAR,
        }
        return {
            "selected_label": labels[prediction],
            "successful_vote_count": 5,
            "failed_vote_count": 0,
            "request_attempt_count": 5,
            "request_retry_count": 0,
            "votes": [],
        }


TASK = {
    "item": {"item_id": "x", "question": "Q", "answer": "gold"},
    "judge_question": "Q", "planning_port": 1, "base_dir": ".",
}


class ProtocolTests(unittest.TestCase):
    def test_text_tool_fallback_parses_single_and_multiple_calls(self):
        content = """<tool_call>
<function=google_search><parameter=query>["alpha", "beta"]</parameter></function>
</tool_call>
<tool_call>
<function=read_page><parameter=url>https://example.com</parameter><parameter=goal>find evidence</parameter></function>
</tool_call>"""
        calls, error = agent_module.parse_text_tool_calls(content, 7)
        self.assertIsNone(error)
        self.assertEqual([row["function"]["name"] for row in calls], ["google_search", "read_page"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"query": ["alpha", "beta"]})
        self.assertEqual(
            json.loads(calls[1]["function"]["arguments"]),
            {"url": "https://example.com", "goal": "find evidence"},
        )
        self.assertEqual([row["id"] for row in calls], ["text_tool_call_7_0", "text_tool_call_7_1"])

    def test_text_tool_fallback_reports_malformed_marker(self):
        calls, error = agent_module.parse_text_tool_calls(
            "<tool_call><function=google_search><parameter=query>x</parameter></function>", 1
        )
        self.assertEqual(calls, [])
        self.assertIn("unbalanced", error)

    @staticmethod
    def _response(content, tool_calls=None):
        return SimpleNamespace(
            content=content, tool_calls=tool_calls, reasoning_content="", reasoning=""
        )

    @staticmethod
    def _bare_agent():
        instance = agent_module.MultiTurnReactAgent.__new__(agent_module.MultiTurnReactAgent)
        instance.llm_generate_cfg = {}
        instance.llm_local_path = "missing-model"
        instance.count_tokens = lambda _messages: 0
        return instance

    def test_text_tool_fallback_executes_and_refills_observation(self):
        agent = self._bare_agent()
        responses = [
            self._response(
                "<tool_call><function=google_search>"
                "<parameter=query>[\"alpha\", \"beta\"]</parameter>"
                "</function></tool_call>"
            ),
            self._response("<answer>done</answer>"),
        ]
        contexts = []

        def call_server(messages, _port):
            contexts.append(copy.deepcopy(messages))
            return responses.pop(0)

        with patch.object(agent, "call_server", side_effect=call_server), patch.object(
            agent, "custom_call_tool", return_value="search evidence"
        ) as tool:
            result = agent._run(
                {"item": {"question": "Q", "answer": "done"}, "planning_port": 1},
                "model",
            )
        self.assertEqual(result["prediction"], "done")
        tool.assert_called_once_with("google_search", {"query": ["alpha", "beta"]})
        second_context = contexts[1]
        self.assertEqual(second_context[-1]["role"], "tool")
        self.assertEqual(second_context[-1]["content"], "search evidence")
        self.assertEqual([m["role"] for m in result["messages"]], ["system", "user", "assistant", "tool", "assistant"])

    def test_malformed_text_tool_feedback_is_refilled(self):
        agent = self._bare_agent()
        responses = [
            self._response(
                "<tool_call><function=google_search><parameter=query>x</parameter></function>"
            ),
            self._response("<answer>done</answer>"),
        ]
        contexts = []

        def call_server(messages, _port):
            contexts.append(copy.deepcopy(messages))
            return responses.pop(0)

        with patch.object(agent, "call_server", side_effect=call_server), patch.object(
            agent, "custom_call_tool"
        ) as tool:
            result = agent._run(
                {"item": {"question": "Q", "answer": "done"}, "planning_port": 1},
                "model",
        )
        tool.assert_not_called()
        feedback = contexts[1][-1]
        self.assertEqual(feedback["role"], "user")
        self.assertIn("tool call malformed", feedback["content"])
        self.assertTrue(any("tool call malformed" in (m.get("content") or "") for m in result["messages"]))

    def test_native_tool_calls_take_priority_over_malformed_text(self):
        agent = self._bare_agent()
        native = SimpleNamespace(
            type="function",
            id="native-1",
            function=SimpleNamespace(
                name="google_search", arguments=json.dumps({"query": ["native"]})
            ),
        )
        responses = [
            self._response("<tool_call>malformed", [native]),
            self._response("<answer>done</answer>"),
        ]
        with patch.object(agent, "call_server", side_effect=responses), patch.object(
            agent, "custom_call_tool", return_value="native evidence"
        ) as tool:
            result = agent._run(
                {"item": {"question": "Q", "answer": "done"}, "planning_port": 1},
                "model",
            )
        tool.assert_called_once_with("google_search", {"query": ["native"]})
        self.assertFalse(any("tool call malformed" in (m.get("content") or "") for m in result["messages"]))

    def test_retry_stops_on_first_explicit_answer(self):
        agent = FakeAgent([result("unclear"), result("missing", formatted=False), result("wrong")])
        row = runner.run_one(agent, TASK, "model", 5, FakeJudge(), "retry@5", 5)
        self.assertEqual(agent.calls, 3)
        self.assertEqual(row["attempt_count"], 3)
        self.assertEqual(row["judge_retry_count"], 1)
        self.assertEqual(row["format_retry_count"], 1)
        self.assertEqual(row["terminal_judge_label"], runner.LABEL_INCORRECT)
        self.assertFalse(row["pass_at_k_success"])

    def test_pass_runs_exactly_five_and_uses_any_correct(self):
        agent = FakeAgent([
            result("wrong"), result("correct"), result("unclear"),
            result("missing", formatted=False), result("judge-error"),
        ])
        row = runner.run_one(agent, TASK, "model", 5, FakeJudge(), "pass@5", 5)
        self.assertEqual(agent.calls, 5)
        self.assertEqual(row["rollout_count"], 5)
        self.assertEqual(row["pass_hits"], 1)
        self.assertTrue(row["pass_at_k_success"])
        self.assertEqual(row["selected_attempt_index"], 1)
        self.assertEqual(row["format_retry_count"], 0)
        self.assertEqual(row["judge_retry_count"], 0)
        self.assertEqual(row["format_failure_count"], 1)
        self.assertEqual(row["judge_error_count"], 1)
        self.assertEqual(row["judge_failed_vote_count"], 5)
        self.assertEqual(row["judge_request_attempt_count"], 30)
        self.assertEqual(row["judge_request_retry_count"], 10)

    def test_pass3_runs_exactly_three_without_generation_retry(self):
        agent = FakeAgent([
            result("unclear"), result("missing", formatted=False), result("correct"),
        ])
        row = runner.run_one(agent, TASK, "model", 5, FakeJudge(), "pass@3", 3)
        self.assertEqual(agent.calls, 3)
        self.assertEqual(row["evaluation_protocol"], "pass@3")
        self.assertEqual(row["attempt_count"], 3)
        self.assertEqual(row["rollout_count"], 3)
        self.assertEqual(row["pass_hits"], 1)
        self.assertTrue(row["pass_at_k_success"])
        self.assertEqual(row["format_retry_count"], 0)
        self.assertEqual(row["judge_retry_count"], 0)
        self.assertNotIn("retry_rollouts", row)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            runner.write_summary(path, [row], {"x"}, "pass@3", 3)
            summary = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(summary["pass_at_3"], 1.0)
        self.assertAlmostEqual(summary["avg_at_3"], 1 / 3)
        self.assertEqual(summary["expected_rollouts"], 3)
        self.assertTrue(summary["rollout_cardinality_ok"])

    def test_pass3_retry5_nests_three_independent_retry_slots(self):
        agent = FakeAgent([
            # Outer slot 0: retry twice, then terminate explicitly incorrect.
            result("unclear"), result("missing", formatted=False), result("wrong"),
            # Outer slot 1: immediately correct.
            result("correct"),
            # Outer slot 2: exhaust initial + five retries without a clear answer.
            *[result("unclear") for _ in range(6)],
        ])
        row = runner.run_one(
            agent, TASK, "model", 5, FakeJudge(), "pass@3+retry@5", 3
        )
        self.assertEqual(agent.calls, 10)
        self.assertEqual(row["rollout_count"], 3)
        self.assertEqual(row["generation_attempt_count"], 10)
        self.assertEqual(row["pass_hits"], 1)
        self.assertTrue(row["pass_at_k_success"])
        self.assertEqual(row["explicit_correct_rollout_count"], 1)
        self.assertEqual(row["explicit_incorrect_rollout_count"], 1)
        self.assertEqual(
            [slot["attempt_count"] for slot in row["retry_rollouts"]], [3, 1, 6]
        )
        self.assertEqual(
            [slot["terminal_judge_label"] for slot in row["retry_rollouts"]],
            [runner.LABEL_INCORRECT, runner.LABEL_CORRECT, None],
        )
        self.assertTrue(row["retry_rollouts"][2]["retry_exhausted"])

    def test_pass3_retry5_can_run_three_rollouts_concurrently(self):
        class ConcurrentAgent:
            def __init__(self):
                self.barrier = threading.Barrier(3)
                self.lock = threading.Lock()
                self.active = 0
                self.peak = 0
                self.calls = 0

            def _run(self, _task, _model):
                with self.lock:
                    self.calls += 1
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                self.barrier.wait(timeout=2)
                with self.lock:
                    self.active -= 1
                return result("wrong")

        agent = ConcurrentAgent()
        row = runner.run_one(
            agent, TASK, "model", 5, FakeJudge(), "pass@3+retry@5", 3, 3
        )
        self.assertEqual(agent.calls, 3)
        self.assertEqual(agent.peak, 3)
        self.assertEqual(row["rollout_count"], 3)
        self.assertEqual(
            [slot["retry_rollout_index"] for slot in row["retry_rollouts"]],
            [0, 1, 2],
        )
        self.assertEqual(
            [slot["attempt_indices"] for slot in row["retry_rollouts"]],
            [[0], [1], [2]],
        )

    def test_pass3_retry5_summary_reports_pass3_and_avg3(self):
        agent = FakeAgent([result("wrong"), result("correct"), result("correct")])
        row = runner.run_one(
            agent, TASK, "model", 5, FakeJudge(), "pass@3+retry@5", 3
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            runner.write_summary(
                path, [row], {"x"}, "pass@3+retry@5", 3
            )
            summary = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(summary["pass_at_3"], 1.0)
        self.assertAlmostEqual(summary["avg_at_3"], 2 / 3)
        self.assertEqual(summary["correct_rollouts"], 2)
        self.assertEqual(summary["expected_rollouts"], 3)

    @staticmethod
    def _vote(index, label=None):
        if label is None:
            return {
                "vote_index": index, "status": "failed",
                "request_attempt_count": 3, "request_retry_count": 2,
                "failed_requests": [{"request_index": i, "error": "bad json", "raw": "{"}
                                    for i in range(3)],
                "error": "bad json",
            }
        return {
            "vote_index": index, "status": "success", "label": label,
            "request_attempt_count": 1, "request_retry_count": 0,
            "failed_requests": [], "raw": "{}",
        }

    def _judge(self):
        return runner.SelfConsistentJudge(
            model="judge", base_url="http://judge/v1", api_key="key",
            concurrency=5, max_request_attempts=3,
        )

    def test_partial_sc5_aggregates_successful_votes(self):
        judge = self._judge()
        slots = {
            0: self._vote(0, runner.LABEL_CORRECT),
            1: self._vote(1, runner.LABEL_CORRECT),
            2: self._vote(2, runner.LABEL_INCORRECT),
            3: self._vote(3, runner.LABEL_INCORRECT),
            4: self._vote(4),
        }
        with patch.object(judge, "_one_vote", side_effect=lambda *args: slots[args[-1]]):
            ledger = judge.classify("Q", "gold", "prediction")
        self.assertEqual(ledger["successful_vote_count"], 4)
        self.assertEqual(ledger["failed_vote_count"], 1)
        self.assertEqual(ledger["selected_label"], runner.LABEL_INCORRECT)
        self.assertEqual(ledger["request_attempt_count"], 7)
        self.assertEqual(ledger["request_retry_count"], 2)
        self.assertEqual(len(ledger["failed_votes"][0]["failed_requests"]), 3)

    def test_one_successful_vote_is_sufficient(self):
        judge = self._judge()
        slots = {i: self._vote(i) for i in range(5)}
        slots[3] = self._vote(3, runner.LABEL_NO_CLEAR)
        with patch.object(judge, "_one_vote", side_effect=lambda *args: slots[args[-1]]):
            ledger = judge.classify("Q", "gold", "prediction")
        self.assertEqual(ledger["successful_vote_count"], 1)
        self.assertEqual(ledger["failed_vote_count"], 4)
        self.assertEqual(ledger["selected_label"], runner.LABEL_NO_CLEAR)

    def test_all_failed_votes_raise_with_complete_ledger(self):
        judge = self._judge()
        with patch.object(judge, "_one_vote", side_effect=lambda *args: self._vote(args[-1])):
            with self.assertRaises(runner.JudgeAllVotesFailed) as caught:
                judge.classify("Q", "gold", "prediction")
        ledger = caught.exception.ledger
        self.assertEqual(ledger["successful_vote_count"], 0)
        self.assertEqual(ledger["failed_vote_count"], 5)
        self.assertEqual(ledger["request_attempt_count"], 15)
        self.assertEqual(ledger["request_retry_count"], 10)

    def test_partial_vote_failure_marks_summary_attrition(self):
        row = {
            "item_id": "x", "evaluation_protocol": "pass@5", "rollout_count": 5,
            "terminal_judge_label": runner.LABEL_CORRECT,
            "explicit_correct_rollout_count": 1, "pass_at_k_success": True,
            "format_retry_count": 0, "format_failure_count": 0,
            "judge_retry_count": 0, "no_clear_answer_count": 0,
            "judge_error_count": 0, "judge_successful_vote_count": 24,
            "judge_failed_vote_count": 1, "judge_request_attempt_count": 27,
            "judge_request_retry_count": 2,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            runner.write_summary(path, [row], {"x"}, "pass@5", 5)
            summary = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "COMPLETED_WITH_ATTRITION")
        self.assertEqual(summary["judge_failed_vote_count"], 1)

    def test_jsonl_reader_retries_transient_partial_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.jsonl"
            path.write_text('{"item_id":"partial', encoding="utf-8")

            def publish_complete_ledger(_delay: float) -> None:
                path.write_text('{"item_id":"complete"}\n', encoding="utf-8")

            with patch.object(runner.time, "sleep", side_effect=publish_complete_ledger) as sleep:
                rows = runner.load_jsonl_stable(path, attempts=2, delay_seconds=0.01)

        self.assertEqual(rows, [{"item_id": "complete"}])
        sleep.assert_called_once_with(0.01)

    def test_vote_request_budget_is_three(self):
        judge = self._judge()

        class Message:
            content = "{invalid json"

        class Choice:
            message = Message()

        class Response:
            choices = [Choice()]

        class Completions:
            calls = 0

            def create(self, **_kwargs):
                self.calls += 1
                return Response()

        completions = Completions()
        client = type("Client", (), {"chat": type("Chat", (), {"completions": completions})()})()
        with patch.object(judge, "_client", return_value=client), patch.object(runner.time, "sleep"):
            vote = judge._one_vote("Q", "gold", "prediction", 0)
        self.assertEqual(completions.calls, 3)
        self.assertEqual(vote["status"], "failed")
        self.assertEqual(vote["request_attempt_count"], 3)
        self.assertEqual(len(vote["failed_requests"]), 3)

    def test_search_requests_top_50_with_one_num_request(self):
        from inference import tool_search

        class Response:
            @staticmethod
            def json():
                return {"organic": [
                    {"title": f"t{i}", "link": f"https://e/{i}", "snippet": f"s{i}"}
                    for i in range(50)
                ]}

        payloads = []

        def request(_method, _url, *, headers, data, timeout):
            self.assertEqual(timeout, (10.0, 30.0))
            del headers
            import json
            payloads.append(json.loads(data))
            return Response()

        with patch.object(tool_search.requests, "request", side_effect=request):
            output = tool_search.Search().google_search_with_serp("query")
        self.assertEqual(len(payloads), 1)
        self.assertEqual(payloads[0]["num"], 50)
        self.assertNotIn("page", payloads[0])
        self.assertIn("50. **[t49]", output)
        self.assertNotIn("51. **[", output)

    def test_search_uses_one_fallback_page_only_when_unique_results_are_short(self):
        from inference import tool_search

        class Response:
            def __init__(self, organic):
                self.organic = organic

            def json(self):
                return {"organic": self.organic}

        payloads = []

        def request(_method, _url, *, headers, data, timeout):
            self.assertEqual(timeout, (10.0, 30.0))
            del headers
            import json
            payload = json.loads(data)
            payloads.append(payload)
            if "page" not in payload:
                rows = [
                    {"title": f"t{i}", "link": f"https://e/{i}", "snippet": f"s{i}"}
                    for i in range(20)
                ]
            else:
                rows = [
                    {"title": f"t{i}", "link": f"https://e/{i}", "snippet": f"s{i}"}
                    for i in range(20, 70)
                ]
            return Response(rows)

        with patch.object(tool_search.requests, "request", side_effect=request):
            output = tool_search.Search().google_search_with_serp("query")
        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[0]["num"], 50)
        self.assertNotIn("page", payloads[0])
        self.assertEqual(payloads[1]["num"], 50)
        self.assertEqual(payloads[1]["page"], 2)
        self.assertIn("50. **[t49]", output)
        self.assertNotIn("51. **[", output)

    def test_serper_visit_extracts_markdown(self):
        from inference import tool_visit

        class Response:
            status_code = 200
            text = ""

            @staticmethod
            def json():
                return {"markdown": "page evidence"}

        visit = tool_visit.Visit()
        with patch.object(tool_visit.requests, "post", return_value=Response()):
            self.assertEqual(visit.serper_readpage("https://example.com"), "page evidence")

    def test_jina_backend_remains_selectable(self):
        from inference import tool_visit

        visit = tool_visit.Visit()
        with patch.object(tool_visit, "VISIT_BACKEND", "jina"), patch.object(
            visit, "jina_readpage", return_value="jina evidence"
        ):
            self.assertEqual(visit.extract_readpage("https://example.com"), "jina evidence")

    def test_visit_extract_error_is_explicit(self):
        from inference import tool_visit

        visit = tool_visit.Visit()
        with patch.object(
            visit, "extract_readpage", return_value="[read_page] Failed to read page: HTTP 403"
        ):
            output = visit.readpage("https://example.com/blocked", "find evidence")
        self.assertTrue(output.startswith("[read_page] extract_error\n"))
        self.assertIn("HTTP 403", output)

    def test_visit_summary_error_is_explicit(self):
        from inference import tool_visit

        visit = tool_visit.Visit()
        with patch.object(visit, "html_readpage", return_value="page evidence"), patch.object(
            visit, "call_server", return_value="not valid json"
        ):
            output = visit.readpage("https://example.com/page", "find evidence")
        self.assertTrue(output.startswith("[read_page] summary_error\n"))
        self.assertIn("summary_json_parse_exhausted", output)


if __name__ == "__main__":
    unittest.main()
