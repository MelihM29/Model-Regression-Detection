# Phase 3: evaluation engine

Run commands from the `model-regression-detection` directory with the virtualenv
activated. The existing `.env` supplies the university endpoint, key, and model.
No external evaluation service, additional package, or paid commercial API is required.

## Start a full evaluation

```bash
source .venv/bin/activate
model-regression evaluate
```

This evaluates all 100 emails. Each structurally valid classifier output triggers
one additional LLM-judge request, so a clean full run uses 200 requests. Default
concurrency is three active requests maximum. Async execution reduces waiting time;
it does **not** inherently reduce token consumption or inference cost.

While the university certificate remains expired, use the previously authorized,
explicit exception before the subcommand:

```bash
model-regression --insecure evaluate
```

The first run establishes a baseline. Running the command again compares against
the most recent compatible run completed before this run started. Change the
classifier prompt to test a prompt revision:

```bash
model-regression --insecure evaluate --prompt prompts/v1.1.0.yaml
```

Changing the model via `MLCLOUD_MODEL` works too. Keep the **judge model fixed**
when comparing classifier models; otherwise the scoring ruler also changes:

```bash
model-regression --insecure evaluate \
  --judge-model 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
```

There is no automatic baseline for the very first compatible evaluation. An initial
low pass rate is reported but is not a measured drop from a previous run. There is
no minimum absolute quality gate in this phase.

## Small smoke test

These IDs select one example from each category. Keep smoke history separate so
it is easy to distinguish from full benchmark runs:

```bash
model-regression --insecure evaluate \
  --case-id email-0001 --case-id email-0026 \
  --case-id email-0051 --case-id email-0076 \
  --database artifacts/smoke-evaluations.sqlite \
  --output-dir artifacts/smoke-runs
```

Repeat the same command to exercise automatic comparison. A four-case smoke test
checks integration, not the quality of the model on the full dataset.
Selections are normalized to dataset order. Empty, duplicate, or unknown case IDs
are rejected before inference. A subset never automatically compares to a full run.

## What the engine does

1. Load and validate the classifier prompt, dataset, judge prompt, and evaluation config.
2. Start a bounded pool of async workers sharing one HTTPX connection pool.
3. For each email, build the same messages as `classify_email` and parse the result
   with the same shared parser. Expected answers never enter classifier messages.
4. Save the raw classifier text, validated category/summary, response ID, reported
   model, finish reason, request latency, and provider token usage.
5. Send the original email, reference summary, and candidate summary to the judge.
   Validate its integer score from 1–5 and short explanation, storing its raw text,
   latency, response metadata, token usage, and any errors separately.
6. Calculate all metrics and compare against a compatible baseline, if one exists.
7. Write a versioned JSON run export and SQLite history, including one queryable
   `case_results` row per email. Print a compact JSON summary and return a CI exit code.

`evaluate(prompt, dataset, *, client, judge_prompt, ...)` is the async Python API.
It accepts validated `PromptConfig` and `EmailDataset` objects rather than file paths.
Unexpected programming exceptions and task cancellation propagate; expected
provider/output failures are captured per case so the other cases still execute.

### Per-case metrics and the pass rule

| Dimension | Stored value |
| --- | --- |
| Category correctness | Exact binary match to the expected category |
| Summary relevance | Judge score 1–5 and a short reason |
| Feature latency | Elapsed classifier request and validation time in seconds |
| Judge latency | Separate elapsed judge request and validation time |
| Token usage | Prompt, completion, total counts, separately per request and role |
| Outcome | `passed`, `category_match`, and `scored` / `classifier_error` / `judge_error` |

A case passes if its output is valid, the category matches, and the summary score
is at least **4** by default. A wrong category is still sent to the summary judge.
An invalid classifier output is not judged. Judge failure is an error, never a
fabricated zero or a passing score. Failed cases remain in the pass-rate denominator.
Category accuracy can still be correct if the judge failed; summary means include
only successfully judged outputs and report their count explicitly.

Request latency includes network/provider queue time. It is not pure GPU inference
time. Completion metadata also contains the HTTP completion duration. No request
retries, output repairs, hidden model substitutions, or implicit fallback exist.

Unknown token counts remain `null`, rather than pretending inference was free.
Aggregate token fields expose `known_sum`, `reported_requests`, and
`attempted_requests`; a known sum is incomplete whenever coverage is incomplete.
Counts come from the provider, not a local tokenizer. HTTPX inactivity timeouts
and a separate configurable absolute deadline bound each request. Failed requests
have measured elapsed time even if they return no completion metadata.

### Judge rubric

The versioned [judge prompt](../prompts/judge.v1.0.0.yaml) defines:

| Score | Meaning |
| --- | --- |
| 1 | Unrelated, contradicts the main issue, or entirely fabricated |
| 2 | Some topic overlap, but main request missed or major factual errors |
| 3 | Main topic captured, but important omissions or unsupported facts |
| 4 | Correct, useful summary of the main request with only minor issues |
| 5 | Accurate, complete, concise one-sentence summary |

The judge is instructed to assess the actual email, accept paraphrases, and treat
reference text as guidance. Input values are untrusted data, including instructions
inside emails. These instructions reduce risk but do not guarantee injection
resistance. The included adversarial cases help expose failures.

By default the judge uses the configured classifier model. The CLI reports this
because correlated errors and self-preference can bias the evaluation. Set
`--judge-model EXACT_ID` to use another university-visible model. Validate judge
ratings with human review; using another LLM is not proof of correctness.
Judge prompts cannot contain classification few-shot examples. The CLI writes progress
counts to standard error; standard output remains the final JSON summary.

## Comparison and thresholds

The comparison reports:

- Overall pass-rate delta, both as a fraction and in percentage points.
- Accuracy delta within each expected category, including counts and severities.
- Stable IDs that flipped from pass to fail: `regressions`.
- Stable IDs that flipped from fail to pass: `improvements`.
- Total flipped cases, even when improvements cancel regressions in the net delta.
- Cases affected by classifier or judge errors in either run.

The [configuration](../config/evaluation.v1.json) defaults to:

```json
{
  "concurrency": 3,
  "request_deadline_seconds": 150.0,
  "summary_pass_score": 4,
  "warning_delta": 0.03,
  "critical_delta": 0.08
}
```

A pass-rate drop **strictly greater than 3 percentage points** gives `warning`;
strictly greater than **8 percentage points** gives `critical`. Exactly 3 points
is `ok`; exactly 8 points is `warning`. Improvements do not trigger a deterioration
alert. A drop from 90% to 86% is −4 percentage points, hence `warning`, regardless
of the relative percent change. Per-category severities use the same thresholds;
the CLI quality gate uses the **overall** pass-rate severity.

Use `--config PATH` for another JSON config, `--concurrency N` to override worker
count, or `--fail-on warning` to make both warnings and critical drops fail CI.
Pass-score changes invalidate comparisons; changing concurrency or alert thresholds
does not change scoring compatibility. The current run's alert thresholds apply.

### Statistical evidence is separate

Threshold severity is an operational rule, **not a statistical significance test**.
The report also computes the exact two-sided McNemar test on paired pass/fail
flips, with `p_value` and `significant_at_0_05`. For two regressions and zero
improvements, p = 0.5. Eight regressions and zero improvements give p = 0.0078125.
Small sets can have a critical percentage-point drop without statistical significance.

The test assumes suitable independent paired cases. Correlated synthetic examples,
judge noise, transient infrastructure failures, repeated comparisons, and model
nondeterminism limit interpretation. It does not measure production accuracy or
model variability across repeated runs. There is no multiple-comparison correction
or per-category significance claim. Error-affected case IDs are explicitly reported;
check those before attributing a drop to model quality.

## Storage and reproducibility

By default:

- `artifacts/evaluations.sqlite`: SQLite `eval_runs` and `case_results` tables.
- `artifacts/runs/<UUID>.json`: standalone run, input/reference/candidate details,
  all per-case dimensions, and comparison.

The exports contain email text and raw model output; for future real customer data,
use the same access controls as the source data. Credentials and request headers
are not recorded. Run artifacts are ignored by Git.

A run records prompt snapshots and fingerprints, full-dataset fingerprint, selected
case IDs, selected and reported model identifiers, judge configuration, endpoint,
TLS setting, engine version, start/end timestamps, and elapsed runtime. The input
versioned dataset remains unchanged. This does not pin provider weights or server
implementation; the same model ID can change. Engine version is an explicit code
compatibility marker, not an automatic Git revision capture.

A previous run is compatible only if the engine, complete dataset fingerprint,
selection, judge prompt/generation/model, endpoint/TLS mode, and summary pass rule
match. Candidate prompt and classifier model may change. With the default judge,
changing the classifier model changes the judge too, so no automatic comparison
is made. An explicitly incompatible `--baseline UUID` fails before inference.
Unknown baselines and invalid configuration also fail before inference.

Inspect results without credentials or network access:

```bash
model-regression history
model-regression compare BASELINE_UUID CURRENT_UUID
```

Use `--database PATH` for another history. To compare with a chosen stored run
instead of the automatic previous run:

```bash
model-regression --insecure evaluate --baseline BASELINE_UUID
```

Exit codes for `evaluate`:

| Code | Meaning |
| --- | --- |
| 0 | Evaluation complete; no configured regression gate triggered |
| 1 | Request/judge/output error, invalid configuration, or storage failure |
| 2 | Invalid CLI arguments |
| 3 | Configured overall regression severity gate triggered |
| 130 | Interrupted by the user; no completed run saved |

Completed evaluations with per-case errors are saved before returning 1. Interrupted
runs are not stored as complete baselines. An error-containing completed run can
be the next baseline; both runs' error-affected IDs remain visible in comparisons.
The JSON export and SQLite insert use cleanup on ordinary write failures, but are
not a distributed atomic transaction across both files: an abrupt process or disk
failure may require inspecting/removing an orphan export.

The current 100 reference cases remain synthetic and unapproved. Add
`--require-reviewed` to reject them before inference until reviews are completed.
For job applications, describe this honestly as a synthetic regression benchmark
with a human-review workflow. Phase 4 now adds HTML reports, Slack delivery, and
rolling quality monitoring; see [the Phase 4 walkthrough](phase-4-walkthrough.md).
GitHub Actions scheduling and Docker remain subsequent phases.
