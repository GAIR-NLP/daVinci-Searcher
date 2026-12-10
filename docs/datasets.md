# Dataset Preparation

Benchmark data and production trajectories are not included in the source release.
Use the original dataset providers and retain their access/license conditions.
The example JSONL in `examples/` contains only two simple demonstration questions.

## Step 1 — Obtain a benchmark

| Benchmark | Source | Reference setup |
| --- | --- | --- |
| BrowseComp | [OpenAI simple-evals](https://github.com/openai/simple-evals/blob/main/browsecomp_eval.py) | Open-web English questions |
| BrowseComp-ZH | [BrowseComp-ZH](https://github.com/PALIN2018/BrowseComp-ZH) | Open-web Chinese questions |
| BrowseComp-Plus | [Tevatron dataset](https://huggingface.co/datasets/Tevatron/browsecomp-plus) | Follow the [full setup steps](browsecomp_plus.md) |
| GAIA | [gaia-benchmark/GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA) | Validation, text-only subset |
| HLE | [skylenage-ai/HLE-Verified](https://huggingface.co/datasets/skylenage-ai/HLE-Verified) | Gold + Revision, text-only subset |
| xbench | [xbench/DeepSearch](https://huggingface.co/datasets/xbench/DeepSearch) | Keep the 2505 and 2510 versions separate |

The retained HLE preparation helper expects revision
`0bc83643672d4f68a5f89998617a639d85e7318b`, ten Gold/Revision Parquet shards,
1,811 source rows and 1,600 text-only eligible rows. A different release requires
an explicit new subset and should not be labeled as the same experiment.

## Step 2 — Normalize fields

The runner's format is one JSON object per line:

```json
{"item_id":"unique-id","question":"A question","answer":"The gold answer"}
```

Generation-only input may omit `answer`. The gold is used by the judge and is not
included in the agent's user prompt. Use the generic local converter for JSONL,
a JSON array, a Parquet file, or a directory of Parquet files:

```bash
python -m scripts.prepare_dataset \
  --input data/my_benchmark/source.jsonl \
  --output data/my_benchmark/standardized_data.jsonl \
  --id-field id --question-field question --answer-field answer
```

Replace field names with those in the source. `--inference-only` permits missing
gold answers. `--keep-field` preserves a named auxiliary field. `--limit N`
selects the first N rows; adding `--seed 20260825` instead samples N without
replacement and retains source order. Duplicate IDs, missing fields, and an
existing destination are rejected. Outer whitespace in IDs, questions and answers
is stripped, matching the historical input normalizer. Source files are never modified.

The BC-Plus converter needs `--decrypt-bcplus` for official obfuscated Parquet
questions; the [BC-Plus guide](browsecomp_plus.md) gives the exact command.

## Step 3 — Reproduce a historical subset when needed

`scripts/prepare_benchmark_subset.py` retains the original seed-20260825 subset
selection and manifests. It uses 130 rows for sources larger than 200 and 100
otherwise, with benchmark-specific source fields and population checks.

```bash
python -m scripts.prepare_benchmark_subset \
  --benchmark hle_tools \
  --source data/hle-verified/data \
  --output-dir data/hle/selected130
```

Supported helper names are `browsecomp_plus`, `hle_tools`, `gaia_text`,
`xbench_ds_2505`, and `xbench_ds_2510`. Its GAIA/xbench sources must already use
the project-normalized `task_id`, `task_question`, and `ground_truth` fields;
it does not download or silently convert arbitrary upstream snapshots. The
generic converter is appropriate for a new source schema.

The historical BrowseComp/BrowseComp-ZH frozen subsets are not bundled. Obtain
and freeze your own inputs, recording revision, source order, sampling seed,
selected IDs, and file hash. Matching the subset size alone does not establish
that published scores have been reproduced.

## Step 4 — Run the corresponding preset

```bash
bash eval/run_evaluation.sh data/hle/selected130/standardized_data.jsonl \
  --benchmark hle --max-workers 4 --rollout-workers 3
```

The seven presets are listed in the [README](../README.md#benchmarks).
All rows in the input file are evaluated unless a prefix is explicitly selected.
The reference GAIA/HLE runs are text only. Although the inherited agent includes
image-message helpers, image-based results are a different configuration and
require a compatible vision server and attachment paths relative to the input file.
