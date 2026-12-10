"""Exercise a relocated repository against local model/summary/judge/sandbox services."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scripts.build_bcplus_index import build_index
from scripts.serve_bcplus_search import Service


class StandaloneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.repo = cls.base / "relocated-code"
        original = Path(__file__).resolve().parents[1]
        shutil.copytree(original, cls.repo, ignore=shutil.ignore_patterns(
            "__pycache__", ".git", ".env", "outputs", "data", "checkpoints"))
        cls.model = cls.base / "tokenizer"
        tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        hf = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")
        hf.chat_template = "{{ messages | tojson }}{% if add_generation_prompt %}assistant{% endif %}"
        hf.save_pretrained(cls.model)
        cls.corpus = cls.base / "corpus.jsonl"
        cls.corpus.write_text(json.dumps({"docid": "1", "url": "https://example.test/alpha", "text": "alpha facts: gold evidence"}) + "\n")
        cls.index = cls.base / "corpus.sqlite"
        build_index(cls.corpus, cls.index, expected_docs=1)
        cls.dataset = cls.base / "questions.jsonl"
        cls.dataset.write_text("".join(json.dumps({"item_id": str(i), "question": f"Find alpha fact {i}", "answer": "gold"}) + "\n" for i in range(2)))
        cls.calls, cls.lock = [], threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def send(self, payload):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.send({"data": [{"id": "davinciSearcher-35B"}, {"id": "gpt-oss-120b"}]})

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with cls.lock:
                    cls.calls.append((self.path, request))
                if self.path == "/run_code":
                    self.send({"status": "Success", "message": "", "compile_result": None,
                               "run_result": {"status": "Finished", "execution_time": 0.01,
                                              "return_code": 0, "stdout": "2\n", "stderr": ""},
                               "executor_pod_name": None, "files": {}})
                    return
                message = {"role": "assistant", "content": "", "reasoning_content": "test reasoning"}
                if self.path.startswith("/summary/"):
                    message["content"] = json.dumps({"evidence": "gold evidence", "summary": "gold"})
                elif self.path.startswith("/judge/"):
                    message["content"] = json.dumps({"label": "CORRECT_EXPLICIT", "extracted_answer": "gold", "reasoning": "matches"})
                else:
                    completed = [m.get("name") for m in request["messages"] if m["role"] == "tool"]
                    if not completed:
                        name, arguments = "google_search", {"query": ["alpha"]}
                    elif completed[-1] == "google_search":
                        name, arguments = "read_page", {"url": "bcp://1", "goal": "find the fact"}
                    elif completed[-1] == "read_page":
                        name, arguments = "PythonInterpreter", {"code": "print(1 + 1)"}
                    else:
                        name, arguments = None, None
                    if name:
                        message["content"] = None
                        message["tool_calls"] = [{"id": "call-" + name, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]
                    else:
                        message["content"] = "<answer>gold</answer>"
                self.send({"id": "chatcmpl-test", "object": "chat.completion", "created": 1,
                           "model": request.get("model", "mock"), "choices": [{"index": 0, "message": message,
                           "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}]})

            def log_message(self, *_args):
                pass

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        offline = cls.base / "offline-test-hooks"
        offline.mkdir()
        # Every child process, including the single-question wrapper's child,
        # gets a tiny page-tokenizer stand-in and a localhost-only HTTP guard.
        (offline / "sitecustomize.py").write_text('''
from urllib.parse import urlparse
import tiktoken, requests, httpx
class Encoding:
    def encode(self, text): return list(text.encode())
    def decode(self, tokens): return bytes(tokens).decode()
tiktoken.get_encoding = lambda name: Encoding()
request = requests.Session.request
send = httpx.Client.send
def allowed(url):
    if urlparse(str(url)).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise RuntimeError("External network is disabled in this test: " + str(url))
def guarded_request(self, method, url, *args, **kwargs):
    allowed(url)
    return request(self, method, url, *args, **kwargs)
def guarded_send(self, request, *args, **kwargs):
    allowed(request.url)
    return send(self, request, *args, **kwargs)
requests.Session.request = guarded_request
httpx.Client.send = guarded_send
''')
        base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.env = {**os.environ, "MODEL_PATH": str(cls.model), "MODEL_NAME": "davinciSearcher-35B",
                   "AGENT_API_BASE_URL": base + "/agent/v1", "AGENT_API_KEY": "EMPTY",
                   "SUMMARY_API_BASE": base + "/summary/v1", "SUMMARY_API_KEY": "EMPTY", "SUMMARY_MODEL_NAME": "gpt-oss-120b",
                   "JUDGE_API_BASE": base + "/judge/v1", "JUDGE_API_KEY": "EMPTY", "JUDGE_MODEL_NAME": "gpt-oss-120b",
                   "SEARCH_BACKEND": "browsecomp_plus", "VISIT_BACKEND": "browsecomp_plus", "SEARCH_TOP_K": "5",
                   "SEARCH_FALLBACK_PAGES": "0", "BC_PLUS_FTS_INDEX": str(cls.index), "BC_PLUS_SEARCH_URL": "",
                   "SANDBOX_FUSION_ENDPOINT": base, "MAX_LLM_CALL_PER_RUN": "8",
                   "DAVINCI_ENV_FILE": str(cls.base / "no.env"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
                   "http_proxy": "http://invalid.test:1", "HTTPS_PROXY": "http://invalid.test:1",
                   "PYTHONPATH": str(offline) + os.pathsep + os.environ.get("PYTHONPATH", "")}

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        cls.tmp.cleanup()

    def cli(self, module, *arguments, ok=True):
        # Keep page-token truncation offline: the tiny test documents do not
        # approach the production cl100k limit, so no tiktoken cache download is needed.
        bootstrap = """
import runpy, sys
from unittest.mock import patch
from inference import tool_visit
with patch.object(tool_visit, 'truncate_to_tokens', side_effect=lambda text, max_tokens=95000: text):
    module = sys.argv[1]
    sys.argv = [module, *sys.argv[2:]]
    runpy.run_module(module, run_name='__main__')
"""
        result = subprocess.run([sys.executable, "-c", bootstrap, module, *map(str, arguments)],
                                cwd=self.repo, env=self.env, capture_output=True, text=True, timeout=90)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def test_generation_resume_scoring_and_online_evaluation(self):
        out = self.base / "inference"
        args = ("--dataset", self.dataset, "--output-file", out / "trajectories.jsonl",
                "--summary-file", out / "summary.json", "--pass-k", "1", "--endpoint-concurrency", "2")
        self.cli("inference.run_inference", *args)
        rows = [json.loads(line) for line in (out / "trajectories.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        for row in rows:
            rollout = row["rollouts"][0]
            self.assertEqual(rollout["prediction"], "gold")
            self.assertTrue(rollout["format_valid"])
            tools = [m for m in rollout["messages"] if m["role"] == "tool"]
            self.assertEqual([m["name"] for m in tools], ["google_search", "read_page", "PythonInterpreter"])
            self.assertIn("gold evidence", tools[1]["content"])
            self.assertIn("2", tools[2]["content"])
            self.assertNotIn("gold", rollout["messages"][1]["content"])
        count = len(self.calls)
        self.cli("inference.run_inference", *args)
        self.assertEqual(len(self.calls), count, "Resume must not regenerate completed questions")
        failed = self.cli("inference.run_inference", *args, "--temperature", "0.2", ok=False)
        self.assertIn("Resume configuration changed", failed.stderr)
        self.assertEqual(len(self.calls), count)
        score_args = ("--predictions", out / "trajectories.jsonl", "--dataset", self.dataset,
                      "--output-file", out / "scored.jsonl", "--summary-file", out / "scores.json")
        self.cli("eval.score_predictions", *score_args)
        self.assertEqual(json.loads((out / "scores.json").read_text())["pass_at_1"], 1.0)
        new_calls = self.calls[count:]
        self.assertEqual(len(new_calls), 10)
        self.assertTrue(all(path.startswith("/judge/") for path, _ in new_calls))
        online = self.base / "online"
        self.cli("eval.run_evaluation", "--dataset", self.dataset,
                 "--output-file", online / "trajectories.jsonl", "--summary-file", online / "summary.json",
                 "--evaluation-protocol", "pass@3", "--max-workers", "2", "--rollout-workers", "3")
        summary = json.loads((online / "summary.json").read_text())
        self.assertEqual(summary["total_rollouts"], 6)
        self.assertEqual(summary["pass_at_3"], 1.0)
        self.assertEqual(summary["average_pass_at_1"], 1.0)

    def test_gold_free_example_and_service_probe(self):
        self.cli("scripts.check_config", "--judge", "--probe")
        self.cli("examples.infer_example", "--question", "Find alpha without a gold answer",
                 "--output-dir", self.base / "single")
        row = json.loads((self.base / "single/trajectories.jsonl").read_text())
        self.assertEqual(row["answer"], "")
        self.assertEqual(row["rollouts"][0]["prediction"], "gold")

    def test_fixed_corpus_schema_and_duplicate_protection(self):
        service = Service(self.index)
        self.assertEqual(service.corpus_size, 1)
        self.assertEqual(service.search("alpha", 5)[0]["docid"], "1")
        self.assertEqual(service.open("1", None)["text"], "alpha facts: gold evidence")
        self.assertIsNone(service.open("absent", None))
        with self.assertRaisesRegex(ValueError, "already exists"):
            build_index(self.corpus, self.index, expected_docs=1)


if __name__ == "__main__":
    unittest.main()
