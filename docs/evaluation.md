# Evaluation

The public runner preserves the explicit-answer classifier and selection policy
from the project-specific Agents-A1 Search harness. A model answer is first checked
for nonempty `<answer>...</answer>` content, then judged against its gold answer.

## Step 1 — Prepare gold answers and a judge

Each input row requires a unique `item_id`, nonempty `question`, and gold `answer`.
All dataset rows are evaluated by default. `--expected-items N` freezes the first
N rows; `--run-items M` processes the first M of that frozen prefix. Freeze a
deterministic subset with the preparation tools before reporting benchmark results.

Set `JUDGE_API_BASE`, `JUDGE_API_KEY`, and `JUDGE_MODEL_NAME` in `.env`. The reference
judge is `gpt-oss-120b`. It must support Chat Completions and JSON-schema structured
responses. Judge keys can be omitted for generation-only inference.

```bash
python -m scripts.check_config --judge --probe
```

## Step 2 — Select the generation protocol

| Protocol | Generation behavior | Reported main score |
| --- | --- | --- |
| `pass@1` | One trajectory, no fresh retry | Correct questions / all questions |
| `pass@3`, `pass@5`, `pass@8` | Exactly k independent trajectories per question | At least one correct trajectory / all questions |
| `retry@5` | Initial attempt plus at most five fresh retries | Terminal correct answers / all questions |
| `pass@3+retry@5` | Three independent retry@5 slots | At least one correct terminal slot / all questions |

In retry mode, malformed answers and `NO_CLEAR_ANSWER` trigger a new trajectory
with fresh context. Both an explicitly correct answer and an explicitly incorrect
answer terminate the slot. Judge infrastructure failure ends that slot as an
error; it does not trigger a new agent generation. There are at most **six**
generation attempts per retry@5 slot, and at most eighteen for one nested
Pass@3 + retry@5 question.

These generation retries are different from bounded HTTP request retries within
a model/tool call. Every generation attempt remains in the output ledger.

```bash
bash eval/run_evaluation.sh examples/questions.jsonl \
  --evaluation-protocol pass@3 --max-workers 2 --rollout-workers 3
```

`--max-workers` limits concurrent questions. `--rollout-workers` controls parallel
trajectories/slots within each question. The example can have at most six active
agent trajectories. `--judge-workers` separately limits simultaneous judge HTTP
requests. When using a protocol preset via `--benchmark`, its value determines
the protocol and search backend listed in the main README.

## Step 3 — Understand Judge SC@5

For each format-valid answer, the judge requests five structured vote slots with
temperature 0.8. Each slot has exactly three allowed application-level request
attempts. Successful votes have one of these labels:

- `CORRECT_EXPLICIT`: a definite answer matching the gold.
- `INCORRECT_EXPLICIT`: a definite but wrong, incomplete, or contradictory answer.
- `NO_CLEAR_ANSWER`: no single definite answer.

The most frequent successful label wins. Ties prioritize `NO_CLEAR_ANSWER`, then
`INCORRECT_EXPLICIT`, then `CORRECT_EXPLICIT`. If some votes fail, the successful
votes still determine the result and the failed votes remain in the ledger. If
all five fail, the attempt is a judge error. The implementation also inherits the
OpenAI client's transport retry defaults; these can issue additional network
attempts within an application-level request and are not counted as vote slots.

## Step 4 — Read scores and failures

`summary.json` uses the fixed supplied-question denominator; failed or exhausted
questions are not silently dropped. It reports:

- `pass_at_k`: fraction of questions with at least one correct trajectory/slot.
- `average_pass_at_1` / `avg_at_k`: correct trajectories/terminal slots divided by
  all N × k trajectories/slots, for Pass@k protocols.
- `format_failure_count`, `judge_error_count`, and failed/successful vote counts.
- Input/terminal cardinality and retry totals.

For nested retries, `rollout_count` counts the three terminal slots, while
`attempt_count`/`generation_attempt_count` includes all low-level generations.
The saved `attempts` and `retry_rollouts` map local retry indices to their slots.
`COMPLETED_WITH_ATTRITION` means the fixed ledger completed with recorded failures;
it is not a reason to silently rerun or omit those samples.

These are SC@5 semantic-judge scores. A GAIA score from this runner is not the
official normalized exact-match metric. A plain Pass@1 or first-attempt score
also must not be presented as equivalent to a retry-augmented score.

## Step 5 — Score an existing generation ledger

```bash
python -m eval.score_predictions \
  --predictions outputs/11-03-2026/inference/demo/trajectories.jsonl \
  --dataset examples/questions.jsonl \
  --output-file outputs/11-03-2026/inference/demo/scored.jsonl \
  --summary-file outputs/11-03-2026/inference/demo/scores.json
```

The dataset must cover exactly the IDs and questions in the generation ledger,
and include gold answers. Each question must have the same number of saved
rollouts. Scoring runs the same format gate and SC@5 judge on every saved rollout,
with no new agent generations. It computes plain Pass@k; it cannot reproduce the
online retry policy from a generation-only sample set.

Use the original output paths to resume. Completed questions are skipped;
input hashes, judge identity, and run manifests prevent incompatible resumes.
Never run multiple writers into the same ledger. Start a new output directory
when changing datasets, model settings, tool backends, or scoring protocols.
