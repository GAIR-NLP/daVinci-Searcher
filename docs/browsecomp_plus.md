# BrowseComp-Plus Setup

BrowseComp-Plus uses a fixed document collection. This release includes the small
retrieval implementation directly:

- [`scripts/build_bcplus_index.py`](../scripts/build_bcplus_index.py): builds the corpus index.
- [`scripts/serve_bcplus_search.py`](../scripts/serve_bcplus_search.py): serves search and document lookup.
- [`inference/tool_search.py`](../inference/tool_search.py) and
  [`inference/tool_visit.py`](../inference/tool_visit.py): connect the agent to the corpus.

These scripts are well below 10 MB. The seven corpus Parquet shards in the
reference snapshot total **1,761,580,486 bytes**; the existing SQLite FTS5 index
is **8,000,868,352 bytes**. These larger assets are not bundled. Index sizes may
vary with SQLite versions and auxiliary indexes; allow at least 15 GB of disk
space for downloaded files, the index, and temporary build files.

## Step 1 — Use the unified environment

From the repository root:

```bash
conda activate davinci-searcher
# If not already installed, run bash setup.sh in this environment.
```

`requirements.txt` already includes PyArrow. Python's standard SQLite library
must support FTS5. No additional conda environment or retriever package is needed.

## Step 2 — Download the corpus and questions

Official sources:

| Asset | URL | Contents |
| --- | --- | --- |
| Corpus | [Tevatron/browsecomp-plus-corpus](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus) | 100,195 documents with `docid`, `url`, and `text` |
| Questions | [Tevatron/browsecomp-plus](https://huggingface.co/datasets/Tevatron/browsecomp-plus) | 830 query IDs and obfuscated questions/answers |

Use direct access for these multi-GB downloads. On an internet-connected machine:

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
unset all_proxy ALL_PROXY ftp_proxy FTP_PROXY no_proxy NO_PROXY
export HF_ENDPOINT=https://huggingface.co
curl --noproxy '*' --fail --silent --show-error --connect-timeout 10 --max-time 30 \
  "$HF_ENDPOINT/api/datasets/Tevatron/browsecomp-plus-corpus" >/dev/null

hf download Tevatron/browsecomp-plus-corpus --repo-type dataset \
  --include 'data/*.parquet' --local-dir data/browsecomp-plus-corpus
hf download Tevatron/browsecomp-plus --repo-type dataset \
  --include 'data/*.parquet' --local-dir data/browsecomp-plus-raw
```

If the native site is slow, retain partial files, set
`HF_ENDPOINT=https://hf-mirror.com`, verify direct access to that endpoint, and
repeat the same commands. Use the same local directories to resume. When a
snapshot must match a published experiment, pass its pinned `--revision` and
retain that revision with the run. Download on the CPU/internet machine if the
GPU host has no external network access.

The official question fields are obfuscated. Convert only the question, answer,
and ID columns locally; benchmark text does not need to be committed to this repo:

```bash
python -m scripts.prepare_dataset \
  --input data/browsecomp-plus-raw/data \
  --output data/browsecomp_plus/standardized_data.jsonl \
  --decrypt-bcplus
```

The helper implements the public de-obfuscation convention in the
[official dataset card](https://huggingface.co/datasets/Tevatron/browsecomp-plus#dataset-structure).
It reads only the necessary Parquet columns and does not expand embedded evidence
or negative-document collections.

For the historical 130-question subset, use the retained seed-20260825 helper
with a de-obfuscated JSONL containing `query_id`, `query`, and `answer`, or take
the same ordered 830-row source through the generic converter with
`--decrypt-bcplus --limit 130 --seed 20260825`. Exact reproduction also requires
the original source order and revision, not just the same row count and seed.

## Step 3 — Build the included BM25 index

```bash
python -m scripts.build_bcplus_index \
  --corpus data/browsecomp-plus-corpus/data \
  --output data/browsecomp_plus/corpus.fts5.sqlite
```

The builder requires exactly 100,195 documents by default, checks unique IDs,
and constructs `docs` plus `docs_fts` using the `unicode61` tokenizer. It publishes
the index only after a successful build and refuses to overwrite an existing
index. This schema is required by the included adapters. An upstream Lucene,
FAISS, or unrelated SQLite index cannot be substituted directly.

## Step 4 — Select direct-file or HTTP access

For the simplest single-host setup, edit `.env`:

```dotenv
SEARCH_BACKEND=browsecomp_plus
VISIT_BACKEND=browsecomp_plus
SEARCH_TOP_K=5
SEARCH_FALLBACK_PAGES=0
BC_PLUS_FTS_INDEX=data/browsecomp_plus/corpus.fts5.sqlite
BC_PLUS_SEARCH_URL=
```

Run commands from the repository root. Both tools use the local read-only index.

For several clients, start the included HTTP service in a separate terminal:

```bash
python -m scripts.serve_bcplus_search \
  --index data/browsecomp_plus/corpus.fts5.sqlite \
  --host 127.0.0.1 --port 18322
```

Then set `BC_PLUS_SEARCH_URL=http://127.0.0.1:18322` in `.env`. The HTTP endpoint
takes precedence over `BC_PLUS_FTS_INDEX`. For remote clients, use an appropriate
bind address and your deployment's network controls.

## Step 5 — Verify retrieval

For HTTP mode:

```bash
curl --noproxy '*' --fail http://127.0.0.1:18322/health
curl --noproxy '*' --fail http://127.0.0.1:18322/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"history of astronomy","k":5}'
```

Health should report `corpus_size: 100195`. Search returns ranked documents
including `docid`. To fetch one, send `{"docid":"<returned docid>"}` to `/open`.
The agent sees `bcp://<docid>` links and can open only documents present in this
corpus. Live-web search and extraction are disabled in this mode.

## Step 6 — Run the evaluation

Configure the agent, `SUMMARY_*`, `JUDGE_*`, and SandboxFusion as in the
[inference tutorial](inference.md). The summarizer is still used to extract
goal-relevant evidence from corpus documents; Serper and Jina keys are not required.

```bash
python -m scripts.check_config --judge --probe
bash eval/run_evaluation.sh data/browsecomp_plus/standardized_data.jsonl \
  --benchmark browsecomp_plus --max-workers 8 --rollout-workers 3
```

The preset uses BM25@5 and three independent retry@5 slots. It evaluates all rows
in the supplied file: use a prepared 130-row file for the reference subset, or
the complete 830-row file for a full evaluation. See [Evaluation](evaluation.md)
for score denominators and retry accounting.
