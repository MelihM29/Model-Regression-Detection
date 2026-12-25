# Model Regression Detection System

This service evaluates a customer-support email classifier against a versioned reference dataset whenever prompts change. It records category correctness, LLM-judged summary quality, latency, and provider token usage; compares compatible runs; produces HTML diffs; and optionally sends Slack notifications. A GitHub Actions gate compares target-branch and proposed prompts using fresh evaluations and fails on critical quality regressions or execution errors. The model runs on the University of Tübingen ML Cloud; the application and its Docker image contain the evaluator, dataset, and reporting code, not model weights. The shipped 100-case dataset is synthetic and its human reviews are pending.

## Repository contract

Repository: [MelihM29/Model-Regression-Detection](https://github.com/MelihM29/Model-Regression-Detection).

This directory is intended to be the **GitHub repository root**. GitHub discovers
`.github/workflows/llm-regression.yml` only at that root. If this project is kept
inside a larger repository, move/adapt the workflow and build paths accordingly.

| Path | Responsibility |
| --- | --- |
| `src/model_regression/` | Typed classifier, async transport, scoring, comparison, storage, reporting |
| `prompts/v*.yaml` | Versioned classifier instructions and few-shot examples |
| `prompts/judge.*.yaml` | Versioned summary-judge instructions |
| `data/datasets/` | Immutable dataset releases with stable case IDs |
| `config/` | Evaluation and reporting policy defaults |
| `ci/` | Dependency-free prompt-change detector |
| `.github/workflows/llm-regression.yml` | Offline tests, container build, live evaluation, PR comment, gate |
| `Dockerfile` | Builder, offline-test target, and nonroot runtime image |
| `artifacts/` | Ignored local SQLite history, JSON results, and HTML reports |

## Runtime requirements and setup

Python 3.11+ is required for local execution. Docker is required for the container
and GitHub workflow. The runtime must reach the configured ML Cloud endpoint.
No GPU is needed on the evaluator host.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
```

Create `.env` from `.env.example` if it does not exist, and supply your university
virtual key and exact account-visible model ID. Preserve an existing populated
`.env`. The CLI loads the specified local file; exported variables take precedence.
Credentials are neither committed nor included in the Docker build context.

| Variable | Requirement / default |
| --- | --- |
| `MLCLOUD_API_KEY` | Required for inference; university virtual key |
| `MLCLOUD_MODEL` | Required for inference; exact available model ID |
| `MLCLOUD_BASE_URL` | `https://llm.mlcloud.uni-tuebingen.de/v1` |
| `MLCLOUD_TIMEOUT_SECONDS` | `120`; HTTP inactivity timeout |
| `SLACK_WEBHOOK_URL` | Optional secret; used only with `evaluate --slack` or `report --slack` |
| `REPORT_BASE_URL` | Optional hosted HTML directory; required for Slack delivery or preview |
| `EVAL_CONFIG_PATH` | `config/evaluation.v1.json`; CLI `--config` selects another file |
| `REPORT_CONFIG_PATH` | `config/reporting.v1.json`; CLI `--report-config` selects another file |

Useful operational commands:

```bash
model-regression models
model-regression validate-prompt prompts/v1.1.0.yaml
model-regression validate-dataset data/datasets/support_emails.v1.0.0.json
model-regression evaluate
model-regression evaluate --prompt prompts/v1.1.0.yaml
model-regression history
model-regression report RUN_ID
model-regression compare BASELINE_UUID CURRENT_UUID
```

The university certificate was observed expired on December 24, 2026. Until the
service certificate is fixed, the explicitly requested local exception is
`model-regression --insecure evaluate`. This disables identity verification for
that invocation. Verified TLS remains the default; Slack always verifies TLS.
Model availability can change; `models` discovers account-visible IDs. The last
successful local model was `deepseek-ai/DeepSeek-V4.1-Flash-1017`.

## Scoring and threshold policy

A case passes when the response is valid JSON, its category matches the reference,
and its summary receives at least 4/5 from the judge. Categories are `billing`,
`account`, `technical`, and `general`; the policy and equal-intent precedence are
specified in [data/README.md](data/README.md). Request/output/judge errors remain
in the denominator and are recorded separately from scored quality failures.

| Policy | File default | Environment override |
| --- | --- | --- |
| Warning pass-rate decline | Strictly greater than 3 percentage points | `EVAL_WARNING_DELTA=0.03` |
| Critical pass-rate decline | Strictly greater than 8 percentage points | `EVAL_CRITICAL_DELTA=0.08` |
| Summary pass score | 4/5 | `EVAL_SUMMARY_PASS_SCORE=4` |
| Active request limit | 3 | `EVAL_CONCURRENCY=3` |
| Absolute request deadline | 150 seconds | `EVAL_REQUEST_DEADLINE_SECONDS=150` |
| Trend length | 20 runs | `REPORT_TREND_RUNS=20` |
| Rolling window | 7 runs | `REPORT_DRIFT_WINDOW=7` |
| Rolling pass-rate minimum | 90% | `REPORT_DRIFT_THRESHOLD=0.90` |

Edit `config/evaluation.v1.json` or `config/reporting.v1.json` to change repository
defaults. Nonempty numeric environment values override the selected file. Invalid,
empty, nonfinite, or inconsistent overrides fail validation. `--concurrency` has
precedence over its environment override. A drop of exactly 8 pp is warning,
not critical; relative percent change is not used. The exact paired McNemar test
is reported separately and does not determine the operational gate.

Slow drift requires a complete compatible window below the minimum with no
individual warning/critical in that window. Execution errors suppress a quality
drift claim. Local `evaluate --fail-on warning` also gates slow drift; the default
blocks critical per-run regressions. CI gates fresh paired regressions and errors;
its per-job history is ephemeral and is not a production drift time series.

## Dataset changes

The current release is `data/datasets/support_emails.v1.0.0.json`: 25 cases per
category, 40 easy / 40 medium / 20 hard, and German/English/mixed-language cases.
The references are AI-authored proposals, not measured production truth.

For additions or label corrections:

- Create a new versioned dataset file; retain the published file unchanged.
- Preserve existing IDs. Assign unused stable IDs such as `email-0101` to new cases.
- Supply `input`, `expected_output.category`, `expected_output.summary`,
  `expected_difficulty`, `language`, `tags`, and `notes` explaining the case's value.
- Set `human_review.status` to `pending` until an actual reviewer checks the label,
  primary intent, summary facts, and edge-case rationale. Approved/rejected records
  require reviewer identity and an aware timestamp.
- Update dataset `version`, `created_at`, and `data/CHANGELOG.md`; preserve truthful
  provenance. The current schema describes synthetic data; adopting real customer
  data requires a deliberate provenance/schema update.
- Validate the new release and select it with `evaluate --dataset PATH` or update
  the CI dataset argument. Dataset revisions intentionally establish a new
  compatibility group; do not compare scores across changed references.

```bash
model-regression validate-dataset data/datasets/support_emails.v1.1.0.json
model-regression dataset-report data/datasets/support_emails.v1.1.0.json
```

The example version above is a future release name, not a file already shipped.
`--require-reviewed` rejects the current unapproved dataset before inference.
Keep evaluation cases separate from few-shot examples. See the
[dataset contract and review process](data/README.md).

## Container operation

```bash
docker build --target test --tag model-regression:test .
docker build --tag model-regression:local .
mkdir -p artifacts
docker run --rm --user "$(id -u):$(id -g)" --env-file .env \
  --mount "type=bind,source=$PWD/artifacts,target=/app/artifacts" \
  model-regression:local evaluate
```

The bind mount persists results and SQLite history on the host. Matching the host
UID/GID avoids Linux bind-mount permission failures; the image otherwise defaults
to nonroot UID/GID 10001. Without a persistent mount, a new container does not retain
the previous container's baseline. The image entrypoint is `model-regression`, and
its default command is `evaluate`; additional arguments replace that default.
The temporary certificate exception is passed before the command:

```bash
docker run --rm --user "$(id -u):$(id -g)" --env-file .env \
  --env EVAL_CRITICAL_DELTA=0.10 \
  --mount "type=bind,source=$PWD/artifacts,target=/app/artifacts" \
  model-regression:local --insecure evaluate
```

Runtime credentials, Slack settings, and threshold overrides come from environment
variables, never Docker build arguments. `requirements.runtime.lock` excludes
pytest/Ruff; the separate `test` stage installs the full tested lock. Both locks
must be updated together. The Python base tag and isolated packaging toolchain
can receive upstream updates; runtime dependency pinning is not a claim of a
bit-for-bit reproducible image. No server starts and no model weights are bundled.

## GitHub CI contract

Every PR creates the stable **LLM regression gate** check. A lightweight content
filter enables live inference only when `prompts/` changes, avoiding pending
required checks on unrelated PRs. Offline tests and image validation run on PRs.
The workflow then:

1. Checks out the target commit and PR head separately.
2. Builds the evaluator image from the target branch. Mounts only proposed prompts
   read-only into the live evaluator; PR Python code and Dockerfile are not used in
   the secret-bearing evaluation job.
3. For an edited classifier YAML, evaluates its target-branch revision as baseline.
   For a newly added version, uses the configured active baseline `prompts/v1.0.0.yaml`.
4. Evaluates the candidate with the same model, dataset, judge, and pass rule.
   Identical baseline/judge pairs are reused within the job.
5. Uploads `index.html`, HTML diffs, JSON runs, SQLite history, and Markdown/JSON
   summaries as the seven-day `llm-regression-reports` artifact.
6. Creates or updates one PR summary comment, then applies the regression exit code.

A normal single-prompt PR uses **400 completion requests**: 200 for a fresh baseline
and 200 for the proposed prompt. There is no cross-PR baseline cache to become stale
or accept data from an untrusted PR. Failed baselines block comparison; errors never
become green results. WARN is nonblocking; critical FAIL and execution ERROR fail
CI. Download the artifact and open `index.html` locally; GitHub artifacts are not
public HTML hosting. Slack/report hosting is not required for this workflow.

Judge filenames follow `judge.*.yaml`. When such a prompt changes, both fresh runs
use the proposed judge, keeping the scoring ruler identical. This checks integration
and classifier quality under that rubric; it does not prove judge calibration.
Deleting versioned YAMLs and prompt symlinks fail validation. Non-YAML-only prompt
changes produce a documented no-inference result. Data and scoring-code changes in
the PR do not change the live gate's target-branch evaluation policy.

The CI entrypoint can also be exercised locally against another prompt directory:

```bash
model-regression --insecure ci --candidate-prompts /path/to/proposed/prompts
```

### Repository activation

Merge these infrastructure files into the default branch before opening the first
evaluated prompt PR: the gate intentionally reads CI code from its target branch.
Configure **Settings → Secrets and variables → Actions**:

| Kind | Name | Value |
| --- | --- | --- |
| Secret | `MLCLOUD_API_KEY` | University virtual key |
| Variable | `MLCLOUD_MODEL` | Exact available model ID |
| Optional variable | `MLCLOUD_BASE_URL` | Override the university endpoint |
| Optional variable | `MLCLOUD_JUDGE_MODEL` | Fixed independent judge model ID |
| Optional variable | `MLCLOUD_ALLOW_INSECURE` | `true` only for the accepted temporary certificate exception |
| Optional variables | `EVAL_*` from the policy table | Numeric policy overrides |
| Optional variable | `MLCLOUD_RUNNER` | Network-reachable runner label; default `ubuntu-24.04` |

The workflow needs permission to write PR comments. Actions are pinned to verified
commit SHAs. The secret-bearing job uses `pull_request`, not `pull_request_target`;
GitHub ordinarily withholds secrets/write tokens from fork PRs. A prompt-changing
fork PR therefore fails the live gate explicitly; review and copy its changes onto
a trusted repository branch. Do not send secrets to untrusted fork code. Use only
trusted repositories with a self-hosted university-connected runner if the endpoint
cannot be reached from GitHub-hosted runners. Current pinned actions require a
runner supporting Node 24.

After a first workflow run, add **LLM regression gate** as a required status check
on the protected/default branch using a branch rule or ruleset. A failed workflow
alone does not prevent merges without that repository setting. Also require the branch
to be up to date before merging so the evaluated baseline matches the current
merge target.

For `MelihM29/Model-Regression-Detection`, this protection was activated on
December 25, 2026: `main` requires the GitHub Actions **LLM regression gate**
check and an up-to-date branch, including for administrators. Other repositories
must configure their own rule. The first successful workflow run is recorded in
[verification evidence](docs/verification.md#github-activation--december-25-2026).

Publishing changes requires authenticated GitHub access and repository write
permissions. Maintainers configure Actions secrets and required checks in the
repository settings. A GitHub password or token should not be pasted into chat.

## Architecture decisions

| Decision | Rationale |
| --- | --- |
| Shared typed messages/output parser | Async evaluation tests the same classification contract as normal inference |
| HTTPX with bounded async workers | Shared connections and controlled provider load without extra orchestration services |
| Explicit provider/model, no retries or repair | Preserve observable failures rather than silently changing the tested feature |
| Separate versioned judge | Make summary scoring inspectable; fix the judge when comparing classifier models |
| Dataset/config fingerprints | Reject comparisons when the benchmark or pass rule changes |
| SQLite plus JSON | Queryable local history with portable, inspectable run exports and no database service |
| Standalone escaped HTML/SVG | Review diffs offline without frontend dependencies or executing model/email content |
| Fresh paired CI baseline | Works on clean runners and reduces deployment/time mismatch versus historical cached scores |
| Base-branch live evaluator | Proposed tests/reference changes cannot silently weaken the current gate |
| Separate test/runtime image stages | Verify the packaged service while keeping development tools out of runtime |
| Explicit optional Slack delivery | Support local/offline reports and expose notification failures independently |

Synthetic references and correlated classifier/judge errors limit quality claims.
Temperature zero is not deterministic; the provider can update weights behind a
stable model ID. Threshold severity and statistical evidence are separate. Treat
reports as a regression signal, not a production-accuracy guarantee.

## Verification and operational references

```bash
python -m pytest -q
ruff check .
ruff format --check .
```

Tests use fake credentials and mock transports and block real network requests.
GitHub validates both the test and runtime container targets. See
[verification notes](docs/verification.md) for what was actually executed in this
workspace, including container/runtime limitations.

- [CI/CD and Docker explanation, activation, and troubleshooting](docs/phase-5-cicd-and-docker.md)
- [Evaluation engine and statistical interpretation](docs/phase-3-walkthrough.md)
- [Reports, Slack, and slow drift](docs/phase-4-walkthrough.md)
- [University ML Cloud service](https://portal.mlcloud.uni-tuebingen.de/user-guide/software_services/local-llm/)
- [GitHub workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax)
- [Required status checks](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)
- [Docker build practices](https://docs.docker.com/build/building/best-practices/)
