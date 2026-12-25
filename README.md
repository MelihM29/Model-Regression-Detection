# Model Regression Detection System

CI for LLM behavior: evaluate prompt changes before they reach users. A support-email
classifier is tested against 100 versioned synthetic emails, with category checks,
LLM-judged summaries, latency, and token usage. HTML diffs show exactly which cases
regressed; a required GitHub check blocks critical declines and execution errors.

## Setup

Requires Python 3.11+ and access to the university LLM API; no local GPU is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
```

If `.env` does not exist, copy `.env.example` to `.env`. Set `MLCLOUD_API_KEY` and
`MLCLOUD_MODEL` to your university credentials/model ID. Never commit `.env`.

```bash
model-regression evaluate                         # Baseline: v1.0.0
model-regression evaluate --prompt prompts/v1.1.0.yaml
model-regression history
model-regression report RUN_ID
```

Results persist under `artifacts/`. If the university's expired-certificate
exception is still needed, use `model-regression --insecure evaluate ...`.
TLS verification is enabled by default.

## Test the regression gate

| Prompt | Purpose |
| --- | --- |
| `prompts/v1.0.0.yaml` | Active baseline |
| `prompts/v1.1.0.yaml` | Few-shot alternative |
| `prompts/v2.0.0.yaml` | **Intentionally bad demo:** always predicts `general` |

Open a PR adding the bad demo prompt to test the complete gate. CI compares it
with a fresh `v1.0.0` baseline. If the model follows the forced category, category
accuracy cannot exceed 25% on this balanced dataset. Inspect the actual scores;
this is controlled fault injection, not a production candidate. Close the test PR
afterward; keep the baseline unchanged.

Every PR runs offline tests and Docker builds. Prompt-YAML changes additionally
run live evaluation (normally 400 requests for one baseline/candidate pair),
upload reports, and post a PR comment. Download `llm-regression-reports` and open
`index.html`. The required **LLM regression gate** check protects `main`.
CI uses target-branch evaluator code and only takes proposed prompts from the PR.
There is no automatic deployment or Slack delivery in CI.

## Scoring and threshold policy

A case passes with a correct category and a summary judge score of at least 4/5.
Execution errors are recorded and fail the CI gate.

| Pass-rate decline | Outcome |
| --- | --- |
| Up to 3 percentage points | PASS |
| More than 3, up to 8 points | WARN; nonblocking |
| More than 8 points | FAIL; blocks merge |

Policy lives in `config/`; validated environment overrides are documented in the
[operations reference](docs/operations.md#scoring-and-threshold-policy).
Persistent local history also tracks a seven-run average below 90% when no
individual run raised a regression alert. Tracking this separately catches
sustained low quality that small per-run changes can miss; CI history is per-job.

## Run with Docker

```bash
docker build --target test -t model-regression:test .
docker build -t model-regression:local .
mkdir -p artifacts
docker run --rm --user "$(id -u):$(id -g)" --env-file .env \
  --mount "type=bind,source=$PWD/artifacts,target=/app/artifacts" \
  model-regression:local evaluate
```

The image packages the evaluator and data; the model runs on the university API.
Slack is optional: configure `SLACK_WEBHOOK_URL` and a report URL, then use
`evaluate --slack` or `report RUN_ID --slack`.

## Documentation

- [End-to-end demo: baseline, regression, HTML report, Slack](docs/portfolio-demo.md)
- [CI/CD, Docker, and GitHub configuration](docs/phase-5-cicd-and-docker.md)
- [Operations, environment variables, and architecture](docs/operations.md)
- [Dataset schema and review process](data/README.md)
- [Verification evidence](docs/verification.md)

The dataset is synthetic and human review is pending. Judge bias and reference
quality limit conclusions; thresholds are operational policy, not proof of
statistical significance or production accuracy.
