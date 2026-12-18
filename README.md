<h1 align="center">daVinci-Searcher: Eliciting Deep Research Capabilities Data Efficiently</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.29038"><img src="https://img.shields.io/badge/arXiv-2612.29038-b31b1b?logo=arxiv" alt="arXiv:2612.29038"></a>
  <a href="https://huggingface.co/LibraTree/davinciSearcher-35B"><img src="https://img.shields.io/badge/Model-davinciSearcher--35B-6f42c1?logo=huggingface" alt="davinciSearcher-35B model on Hugging Face"></a>
  <a href="https://huggingface.co/datasets/LibraTree/davinciSearcher-Trajectory-2K"><img src="https://img.shields.io/badge/Dataset-davinciSearcher--Trajectory--2K-0969da?logo=huggingface" alt="davinciSearcher-Trajectory-2K dataset on Hugging Face"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#inference-and-evaluation">Inference and Evaluation</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#citation">Citation</a>
</p>

**daVinci-Searcher** uses supervised fine-tuning on just **2,000 curated trajectories**
to train deep research agents. The training pipeline synthesizes verifiable
multi-entity questions from Wikidata and filters out repetitive reasoning in
teacher trajectories. The 35B agent, based on Qwen3.5-35B-A3B, scores **66.4%** on
BrowseComp and **60.8%** on BrowseComp-zh, with a **62.8%** macro average across
six research benchmarks.

## Quick Start

### 1. Set up one environment

Use Linux with an NVIDIA GPU for local model serving. All serving, inference,
evaluation, and data preparation dependencies are installed into the same environment:

```bash
conda create -n davinci-searcher python=3.11 -y
conda activate davinci-searcher
bash setup.sh
```

`requirements.txt` pins SGLang 0.5.12.post1, Transformers 5.6.0, and the compatible
OpenAI Python client 2.6.1. The scripts use direct connections and clear common
proxy variables in their own processes. Run installation and downloads on a machine
with internet access; a GPU server can then use the same environment and local files.

### 2. Configure the model and tools

Arrange the HF model alongside this repository:

```text
parent/
├── Davinci-Searcher/          # This repository
└── davinciSearcher-35B/       # HF weights, config, tokenizer, chat template
```

```bash
cp .env.example .env
# Edit .env before continuing.
```

| Setting | Purpose |
| --- | --- |
| `MODEL_PATH` | Local HF checkpoint; defaults to `../davinciSearcher-35B` |
| `MODEL_NAME`, `AGENT_API_BASE_URL`, `AGENT_API_KEY` | Agent model ID and API endpoint |
| `SERPER_KEY_ID` | [Serper](https://serper.dev/) key for Google search and page extraction |
| `SUMMARY_API_BASE`, `SUMMARY_API_KEY`, `SUMMARY_MODEL_NAME` | A running model endpoint that summarizes extracted pages |
| `SANDBOX_FUSION_ENDPOINT` | A running SandboxFusion server for Python execution |
| `JUDGE_API_BASE`, `JUDGE_API_KEY`, `JUDGE_MODEL_NAME` | A judge endpoint, required for evaluation |

The reference experiments used **gpt-oss-120b** for both summary and judge roles.
Point these settings at your own service. The two roles may share one endpoint;
`serve.sh` below launches the agent model only. Inference itself does not need a judge.
For a local unauthenticated model server, use `EMPTY` as the API key.

### 3. Start the model and Python sandbox

In one terminal, with the same conda environment active:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash inference/serve.sh --tp-size 2
```

The launcher serves `davinciSearcher-35B` at `http://127.0.0.1:8000/v1`, using BF16,
a 262,144-token server context, the `qwen3` reasoning parser, and the
`qwen3_coder` tool parser. The checkpoint contains approximately 72 GB of files;
GPU memory must also accommodate the KV cache and runtime. Adjust tensor parallelism,
context length, and concurrency for your hardware. The reference deployment used H200 GPUs.

Start a Python sandbox in another terminal, following the
[SandboxFusion deployment guide](https://bytedance.github.io/SandboxFusion/docs/docs/get-started/):

```bash
docker run --rm -it -p 127.0.0.1:8080:8080 \
  volcengine/sandbox-fusion:server-20250609
```

The Python SDK is included in `requirements.txt`; this Docker service supplies
the separate execution runtime. See [Inference](docs/inference.md) for service
checks, a remote agent endpoint, multiple GPUs, and stopping the model server.

### 4. Run a question

With `.env` configured and services running:

```bash
python -m scripts.check_config --probe
python examples/infer_example.py \
  --question "In what year was Python 3.0 first released? Verify it using an official source."
```

The console prints tool interactions and the final answer. Full messages, tool
results, predictions, and completion status are saved under
`outputs/<MM-DD-YYYY>/example/<run>/`.

## Inference and Evaluation

### Batch inference

Input is JSONL with a unique `item_id` and a `question`; `answer` is optional for
generation. A two-question example is included:

```bash
bash inference/run_inference.sh examples/questions.jsonl \
  --pass-k 1 --endpoint-concurrency 4 \
  --output-dir outputs/11-03-2026/inference/demo
```

For custom questions, endpoint configuration, sampling parameters, resume behavior,
and the output schema, see the [complete inference tutorial](docs/inference.md).

### Evaluate while generating

Evaluation inputs also require gold `answer` values:

```bash
python -m scripts.check_config --judge --probe
bash eval/run_evaluation.sh examples/questions.jsonl \
  --evaluation-protocol pass@1 --max-workers 2
```

Run the reference protocol for a prepared benchmark:

```bash
bash eval/run_evaluation.sh data/browsecomp/standardized_data.jsonl \
  --benchmark browsecomp --max-workers 8 --rollout-workers 3
```

### Score saved inference outputs

```bash
python -m eval.score_predictions \
  --predictions outputs/11-03-2026/inference/demo/trajectories.jsonl \
  --dataset examples/questions.jsonl \
  --output-file outputs/11-03-2026/inference/demo/scored.jsonl \
  --summary-file outputs/11-03-2026/inference/demo/scores.json
```

This uses the judge only and scores every saved rollout. The
[evaluation guide](docs/evaluation.md) explains SC@5 voting, Pass@k, average Pass@1,
retry@5, failure accounting, and the distinction between online retry evaluation
and scoring a fixed set of predictions.

## Benchmarks

| Benchmark preset | Search source | Reference protocol | Reference subset |
| --- | --- | --- | --- |
| `browsecomp` | Live web, Search@50 | Pass@3 + retry@5 | 130 |
| `browsecomp_zh` | Live web, Search@50 | Pass@3 + retry@5 | 130 |
| `browsecomp_plus` | Fixed corpus, BM25@5 | Pass@3 + retry@5 | 130 |
| `gaia` | Live web, Search@50 | Pass@3 | 100, text only |
| `hle` | Live web, Search@50 | Pass@3 | 130, text only |
| `xbench_2505` | Live web, Search@50 | Pass@3 | 100 |
| `xbench_2510` | Live web, Search@50 | Pass@3 | 100 |

Presets select the protocol and tools; they evaluate all rows in the supplied
file and do not silently sample a subset. See [dataset preparation](docs/datasets.md)
for source URLs, field conversion, and the retained historical subset helper.

**BrowseComp-Plus setup:** the small retrieval tools are included in `scripts/`.
The corpus and index exceed 10 MB and are downloaded/built separately. Follow
[BrowseComp-Plus: download, build, configure, and evaluate](docs/browsecomp_plus.md).
No external retriever repository, Java, FAISS, or embedding model is required for
this SQLite FTS5 backend.

## Repository Structure

```text
Davinci-Searcher/
├── README.md
├── LICENSE / NOTICE
├── requirements.txt            # One environment for all components
├── setup.sh
├── .env.example
├── inference/
│   ├── agent.py                 # Multi-turn agent and tool-call parsing
│   ├── prompt.py                # System, tool, and summarizer prompts
│   ├── tool_search.py           # Serper / fixed-corpus search
│   ├── tool_visit.py            # Extraction and evidence summaries
│   ├── tool_python.py           # SandboxFusion client
│   ├── run_inference.py / .sh   # Generation-only batch runner
│   └── serve.py / .sh           # SGLang launcher
├── eval/
│   ├── run_evaluation.py / .sh  # Generation + SC@5 evaluation
│   └── score_predictions.py    # Judge existing trajectories
├── examples/
│   ├── infer_example.py
│   └── questions.jsonl
├── scripts/                    # Configuration checks and dataset/index tools
├── docs/
│   ├── inference.md
│   ├── evaluation.md
│   ├── datasets.md
│   └── browsecomp_plus.md
└── tests/                      # Offline protocol and integration checks
```

## Validation

```bash
python -m unittest discover -s tests -v
```

Tests exercise retry/selection semantics, tool-call replay, concurrent rollout
scheduling, corpus retrieval, and CLI integration with local mock services. They
do not require GPUs, production API keys, or benchmark downloads.

## Acknowledgements and License

The harness builds on [Agents-A1](https://github.com/InternScience/Agents-A1).
The repository and documentation layout follows the organization of
[GeoVista](https://github.com/ekonwang/GeoVista).
Serving uses [SGLang](https://github.com/sgl-project/sglang), and Python execution
uses [SandboxFusion](https://github.com/bytedance/SandboxFusion).

Code is provided under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for source
provenance and release adaptations. Model weights and benchmark datasets retain
their respective licenses.

## Citation

```bibtex
@misc{wang2026davincisearcherelicitingdeepresearch,
  title={daVinci-Searcher: Eliciting Deep Research Capabilities Data Efficiently},
  author={Yikun Wang and Zhen Huang and Xuefeng Li and Chenglin Li and Shijie Xia and Pengfei Liu},
  year={2026},
  eprint={2612.29038},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2612.29038},
}
```
