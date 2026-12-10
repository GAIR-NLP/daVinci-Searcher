# Inference Tutorial

## Step 1 — Install and locate the HF model

Follow the [Quick Start](../README.md#quick-start) to create the single
`davinci-searcher` conda environment and install `requirements.txt` with `setup.sh`.
The same environment runs SGLang, the agent client, evaluation, and data tools.

Set `MODEL_PATH` in `.env` to your local HF directory. The default is
`../davinciSearcher-35B`, next to the repository. Keep all 15 safetensors shards,
`model.safetensors.index.json`, model config, tokenizer assets, and chat template
together. A local tokenizer is required even when the model is served remotely.
It enforces the agent's context budget using the model's own chat template.

The code release does not assume a published Hugging Face model repository ID.
Use the separately supplied checkpoint; no base Qwen model is substituted.

## Step 2 — Start or connect to the agent endpoint

Run the server in the foreground in a separate terminal:

```bash
conda activate davinci-searcher
CUDA_VISIBLE_DEVICES=0,1 bash inference/serve.sh \
  --tp-size 2 --dp-size 1 --port 8000 --context-length 262144
```

For the original 8-H200 serving topology:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash inference/serve.sh \
  --tp-size 2 --dp-size 4 --port 8000
```

The launcher supplies `--reasoning-parser qwen3` and
`--tool-call-parser qwen3_coder`. These preserve structured tool calls and the
separate reasoning field expected by this harness. Additional SGLang arguments
are forwarded, and `--dry-run` prints the command without starting a server.
See the [SGLang API guide](https://docs.sglang.io/docs/basic_usage/send_request)
for the server's OpenAI-compatible `/v1` interface.

For a server running elsewhere, set these values in `.env`:

```dotenv
MODEL_NAME=davinciSearcher-35B
MODEL_PATH=../davinciSearcher-35B
AGENT_API_BASE_URL=https://your-model-host.example/v1
AGENT_API_KEY=your-agent-api-key
```

`MODEL_NAME` must match an ID returned by the server's `/v1/models` endpoint.
The local model path is used for tokenization, not to start another model instance.
For a remote host, expose the model endpoint using your own deployment's network
configuration; the included launcher binds to loopback by default.

## Step 3 — Configure Search, read_page, and Python

The agent receives three tool schemas:

| Tool | Configuration | Returned observation |
| --- | --- | --- |
| `google_search` | `SERPER_KEY_ID`, `SEARCH_TOP_K=50` | Ranked title/URL/snippet results |
| `read_page` | Serper extraction plus `SUMMARY_*` | Evidence and a goal-focused summary |
| `PythonInterpreter` | `SANDBOX_FUSION_ENDPOINT` | Sandbox stdout/stderr |

`VISIT_BACKEND=serper` is the reference open-web extractor. To use Jina instead,
set `VISIT_BACKEND=jina` and `JINA_API_KEYS` to one Jina API key. This is a different
tool configuration and should be reported when comparing results.

For `SUMMARY_API_BASE`, `SUMMARY_API_KEY`, and `SUMMARY_MODEL_NAME`, configure an
already running model service. The reference used `gpt-oss-120b`. Summary and
judge may share a service; neither is launched implicitly by the agent launcher.
The summarizer receives webpage content and the visit goal and returns JSON with
`evidence` and `summary` fields.

Python requires a SandboxFusion server. The SDK installed by `requirements.txt`
does not start that server. The Docker command in the Quick Start provides it;
the [upstream setup guide](https://bytedance.github.io/SandboxFusion/docs/docs/get-started/)
also documents deployment alternatives. To check a running local sandbox:

```bash
curl --noproxy '*' --fail http://127.0.0.1:8080/run_code \
  -H 'Content-Type: application/json' \
  -d '{"code":"print(1 + 1)","language":"python"}'
```

Expect a successful execution with `2` in stdout. Agent-generated Python is sent
to this service; the client does not execute it directly on the host.
For fixed-corpus Search/read_page, follow [BrowseComp-Plus](browsecomp_plus.md).

## Step 4 — Check configuration and run a single question

```bash
python -m scripts.check_config          # Local configuration/tokenizer checks
python -m scripts.check_config --probe  # Also checks model endpoints and IDs
python examples/infer_example.py \
  --question "In what year was Python 3.0 first released? Verify it with an official source." \
  --output-dir outputs/11-03-2026/example/python_release
```

Use the current date for a new run. An omitted `--output-dir` automatically creates
a dated directory. `.env` is loaded from the repository root, and exported shell
variables override it. `DAVINCI_ENV_FILE` selects another dotenv file. API keys are
not included in the run manifest. The entrypoint clears common proxy variables
before requests; the configuration probe verifies direct model routes.

The single-question command displays the final answer and writes the full
trajectory. The agent uses `<answer>...</answer>` to mark its final answer;
the saved `prediction` contains the answer payload without these tags.

## Step 5 — Run a batch or multiple samples

Prepare a JSONL file:

```json
{"item_id":"q1","question":"In what year was Python 3.0 first released?"}
{"item_id":"q2","question":"What is the capital of France?"}
```

Each ID must be unique. Gold answers are optional for inference; include `answer`
if you will score this file later. See [dataset preparation](datasets.md).

```bash
bash inference/run_inference.sh examples/questions.jsonl \
  --pass-k 3 --endpoint-concurrency 4 \
  --output-dir outputs/11-03-2026/inference/demo
```

This produces exactly three independent trajectories per question, with no
correctness judging or replacement of malformed outputs. `--endpoint-concurrency`
limits concurrent trajectories per endpoint. A question is written only after all
of its trajectories finish.

For multiple independently served replicas, repeat `--agent-endpoint`:

```bash
python -m inference.run_inference \
  --dataset examples/questions.jsonl \
  --agent-endpoint replica0=http://127.0.0.1:8000/v1 \
  --agent-endpoint replica1=http://127.0.0.1:8002/v1 \
  --pass-k 3 --endpoint-concurrency 4 \
  --output-file outputs/11-03-2026/inference/multi/trajectories.jsonl \
  --summary-file outputs/11-03-2026/inference/multi/summary.json
```

Replicas must serve the same model ID; `AGENT_API_KEY` applies to every replica.

## Step 6 — Sampling, context, and outputs

| Setting | Default | Meaning |
| --- | --- | --- |
| `--temperature` | 0.85 | Agent sampling temperature |
| `--top-p` | 0.95 | Nucleus sampling |
| `--top-k` | -1 | Omit the server-specific top-k override |
| `--presence-penalty` | 1.1 | Agent presence penalty |
| `--max-context-tokens` | 131072 | Client tool-use budget, measured with the local tokenizer |
| `MAX_LLM_CALL_PER_RUN` | 300 | Model turns per trajectory; not the number of individual tools |
| Server context | 262144 | Space for input, tool observations, and generated tokens |

The client uses a smaller budget than the server so it can request a final answer
after an observation crosses the tool-use budget. Token-counting failures are
recorded as errors rather than silently disabling the context limit. Each
trajectory also retains the source harness's 150-minute timeout.

The output directory contains:

- `trajectories.jsonl`: one row per question, with ordered `rollouts`, their full
  `messages`, `prediction`, `termination`, timing, and format status.
- `summary.json`: fixed input count and rollout completion/format-error totals.
  Format validity is not answer accuracy.
- `trajectories.jsonl.manifest.json`: input/tokenizer/code hashes and configuration
  used to guard resume compatibility.

Repeat the same command with the same output directory to resume. Completed
questions are skipped. If interrupted during a question, that question is rerun
because its full set of trajectories has not yet been committed. Do not run two
writers against one output ledger. A configuration change requires a new output
directory; a larger `--run-items` may extend a frozen `--expected-items` prefix.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing tokenizer or context-counting error | Complete local tokenizer files and the checkpoint's original chat template |
| Model not found / 404 | `MODEL_NAME` and the `/v1` endpoint; run `check_config --probe` |
| Search or page extraction errors | Serper key, direct connectivity, and `VISIT_BACKEND` |
| `summary_error` | Summary endpoint availability and valid evidence/summary JSON |
| Python tool errors | The SandboxFusion server is reachable, not just the SDK installed |
| GPU out of memory | Lower concurrency/context or increase tensor parallelism |
| Resume configuration changed | Keep the original configuration or start a new output directory |

Stop a foreground SGLang server with Ctrl-C and allow it to release its GPU
workers. For a supervised server, terminate its API server gracefully. Keep
unrelated processes on a shared GPU host intact.
