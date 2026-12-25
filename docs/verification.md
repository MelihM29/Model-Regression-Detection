# Verification notes

Date: December 24, 2026.

## Local implementation

- Created an isolated Python 3.11 virtual environment in `.venv`.
- Installed the package in editable mode, including its console entry point.
- Recorded exact application and test dependency versions in `requirements.lock`.
- Ran the combined Phase 1 and Phase 2 offline test suite: **123 tests passed**.
- Checked formatting and lint with Ruff.
- Validated both bundled prompt configurations through the installed CLI.

The tests cover runtime contracts, invalid inputs, safe prompt loading, duplicate
YAML keys, prompt fingerprints, few-shot message construction, all three response
formats, provider errors, truncated/refused/invalid output, credentials, CLI I/O,
and environment-file precedence. HTTP calls use mock transports and fake keys.
The populated project `.env` is excluded from test loading, and real HTTP transport
is blocked in tests. Explicit temporary dotenv fixtures remain supported.

## Phase 2 dataset verification

- Created `data/datasets/support_emails.v1.0.0.json` with 100 distinct synthetic emails.
- Validated 25 cases per category; 40 easy, 40 medium, and 20 hard examples.
- Validated 48 German, 36 English, and 16 mixed-language inputs.
- Confirmed unique IDs and normalized inputs and no exact duplicates of prompt examples
  or the demonstration billing email.
- Checked all per-case input/output contracts, required notes, tags, and provenance.
- Matched the checked-in JSON Schema against the runtime models.
- Generated `artifacts/dataset-review.html`, with filtering and escaped email content.
- Confirmed that normal validation exits 0 while `--require-reviewed` exits 1 because
  all 100 human reviews are pending.

Dataset SHA-256:

```text
ce5cdc9a05031f2d324a34d9ba0492d1ea63c0fc80470353f28a262c6eec6a23
```

These are structural and workflow checks. The references were AI-authored at the
user's explicit request and have not received human approval. No model evaluation
over the 100-case set or production accuracy measurement was performed in Phase 2.

## Initial connection with certificate verification

An ML Cloud API key was already present in the environment. It was not displayed,
copied into a file, or included in test fixtures.

The installed model-discovery command was attempted against the configured
university host. DNS resolution succeeded, but the TLS handshake failed with:

```text
[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: certificate has expired
```

The failure occurred before an authenticated HTTP request could complete. No
model IDs were discovered, no model was selected automatically, and no completion
requests were made. This check therefore does not establish that the credential,
a particular model, or a structured-output mode works with the live service.

An independent OpenSSL verification reported an expired leaf certificate for
`llm.mlcloud.uni-tuebingen.de`, with `notAfter=Dec 24 07:25:27 2026 GMT`
(December 24, 2026 at 08:25:27 CET). The service administrator needs to investigate
certificate renewal. TLS verification remains enabled in the client, which now
reports certificate verification failures explicitly. An explicit temporary
exception was added later at the user's request, as described below.

## User-authorized temporary certificate exception

The user explicitly requested access despite the expired certificate, matching the
exception they had already accepted in their browser. A request to `/v1/models`
with TLS certificate verification disabled returned HTTP 200 and a model list.
This verifies that the configured credential can access model discovery through
that connection mode.

One returned model was `Qwen/Qwen3.6-35B-A3B`. It was explicitly selected for the
subsequent smoke checks. No automatic provider or model fallback was added.

The CLI now supports `--insecure` before the subcommand. It disables certificate
verification only for that invocation and prints a warning to standard error.
Tests verify the default verified mode and the explicit exception, including the
value passed to HTTPX. The certificate exception does not modify global settings,
credential files, or the system trust store. Traffic remains encrypted in this
mode, but the server's identity is not verified.

Actual completion requests were then attempted through the installed classifier:

| Model | Input and prompt | Outcome |
| --- | --- | --- |
| `Qwen/Qwen3.6-35B-A3B` | Synthetic billing email, `v1.0.0` | Read timeout after 120 seconds |
| `Qwen/Qwen3.6-35B-A3B` | Synthetic German password-reset email, `v1.1.0` | Read timeout after 120 seconds |
| `google/gemma-4-31B-it-qat-w4a16-ct` | Synthetic billing email, `v1.0.0` | Read timeout after 45 seconds |

A separate diagnostic request to Gemma asked only for `OK`, requested at most 16
tokens, and omitted JSON mode. That also raised a read timeout after 30 seconds.
Thus a completion timeout was reproduced independently of the classifier prompt
and structured-output mode. The underlying cause remains unresolved; model-list
availability alone does not establish that inference is healthy or responsive.

The optional certificate exception resolved the observed TLS connection barrier,
but it did not resolve those Qwen and Gemma inference timeouts.

## Successful DeepSeek smoke checks

The user's `.env` initially selected `deepseek-ai/DeepSeek-V4-Flash-0731`, which was
not returned by model discovery. The API key from that file successfully accessed
the model list. A direct classifier check explicitly selecting the advertised
`deepseek-ai/DeepSeek-V4.1-Flash-1017` returned a valid `account` classification for
a synthetic password-reset email in approximately 3.4 seconds.

After the user explicitly requested the new model, only `MLCLOUD_MODEL` was updated
in `.env`. The installed CLI then ran successfully with that configuration:

```bash
model-regression --insecure classify --email-file examples/billing_email.txt
```

It returned a valid `billing` classification and this summary:

> The customer reports being charged twice for the December subscription and requests a refund for the duplicate payment.

Both successful checks used prompt `v1.0.0` and the explicitly authorized temporary
certificate exception. The key was not printed. These checks verify the live feature
path for two synthetic inputs, not overall accuracy, a quality improvement, or a
golden-dataset regression gate. Certificate verification remains enabled by default.

## Repeat the live smoke check

From the project directory, on a machine that can establish a verified university
connection:

```bash
source .venv/bin/activate
model-regression models
```

Set `MLCLOUD_MODEL` to one of the returned IDs in your environment or `.env`, then:

```bash
model-regression classify --email-file examples/billing_email.txt
model-regression classify --prompt prompts/v1.1.0.yaml --email 'I cannot reset my password.'
```

If you explicitly accept the temporary certificate exception while the certificate
is expired, use `model-regression --insecure models` and
`model-regression --insecure classify ...` instead. The option must precede the
subcommand. It does not change the default for later invocations.

The first example should produce a `billing` classification; the second should
produce `account`. Inspect summary accuracy as well as schema validity. These are
synthetic smoke examples, not evidence that either prompt performs better overall.

If the provider explicitly rejects `response_format`, use a separately versioned
prompt with a supported mode, as explained in the README. Schema validation of
the returned JSON remains active in every mode.

## Phase 3 evaluation engine verification — December 24, 2026

The complete offline suite now passes **182 tests** (123 existing, 59 additional).
`ruff check .` and `ruff format --check .` also pass. Offline tests block real sync
and async HTTP transports and use fake credentials. Coverage includes:

- A complete 100-case mocked run and typed JSON round-trip.
- Actual async overlap bounded by the configured worker limit.
- No reference labels in classifier messages; independently selected judge model.
- Raw invalid/truncated outputs retained; refusals/envelope errors and HTTP failures
  recorded without retries, redirects, or leaking provider error bodies.
- Invalid 1–5 judge scores, separate judge JSON schema, missing/invalid token usage,
  request deadlines, per-case error handling, progress callbacks, and pass cutoffs.
- Strict threshold boundaries, paired flip lists, exact McNemar p-values,
  compatibility rules, SQLite/JSON persistence, duplicate protection and rollback.
- CLI automatic baselines, offline comparison/history, no-inference baseline rejection,
  configured warning/critical exit codes, and persistence of failed evaluations.

Two **real four-case evaluations** completed against the configured university
`deepseek-ai/DeepSeek-V4.1-Flash-1017`. Both used the same model as judge, judge prompt
`prompts/judge.v1.0.0.yaml`, and the explicitly requested TLS exception. Selected IDs:
`email-0001`, `email-0026`, `email-0051`, `email-0076` (one case per category).

| Classifier prompt | Run UUID | Passed | Category accuracy | Mean summary score | Errors |
| --- | --- | --- | --- | --- | --- |
| `v1.0.0` | `13fc8e7e-ba7e-4598-bb38-9e3107663bea` | 4/4 | 100% | 5.00/5 | 0 |
| `v1.1.0` | `23527fed-1f4a-4668-ba40-179fa8061b28` | 4/4 | 100% | 4.75/5 | 0 |

The second run automatically found the first run in
`artifacts/smoke-evaluations.sqlite`. Reported pass-rate delta was 0 percentage
points, severity `ok`, with no regressions/improvements and exact McNemar p = 1.
Both roles reported complete token usage: first run 1,976 classifier + 2,293 judge
tokens; second run 2,471 classifier + 2,676 judge tokens. These totals include
provider-reported completion tokens and must not be interpreted as just visible
summary length. Each run made eight successful completion requests.

The JSON exports are in `artifacts/smoke-runs/` under their UUID filenames. Offline
`history` was verified against this real SQLite database. The default full-benchmark
history remains separate from this smoke-test history.

**A live evaluation of all 100 emails was not performed.** The 100-case execution
path was tested with mocks. Four cases cannot establish model accuracy, prompt
superiority, or judge calibration. The references remain synthetic and pending
human review. Correlated classifier/judge behavior is an additional limitation.

## Phase 4 reporting and alert verification — December 25, 2026

The complete offline suite passes **235 tests** (53 new reporting/alert tests in
addition to the 182 Phase 3 tests). Ruff lint and formatting checks pass. No new
application or development dependencies were required.

New checks include:

- HTML metadata, scorecards, all regressed cases with old/new/raw outputs, an
  inline SVG trend chart, one-point history, and moving-average warmup history.
- Escaping adversarial email text, model output, model IDs, notes, judge reasons,
  and error text; report filename and hosted URL validation.
- A seven-run example of 94%, 92%, 90%, 88%, 86%, 84%, 82%: every per-run decline
  is 2 pp, while the mean is 88%, correctly producing a slow-drift warning.
- Insufficient history, exactly-on-threshold behavior, configurable window,
  prior regression alerts, errors in the window, incompatible/future runs,
  archived baseline selection, and current-run deduplication.
- Slack PASS/WARN/FAIL payload structure, full-report buttons, dry runs, strict
  TLS despite inference exceptions, mocked HTTP success/rejection/redirect/timeout,
  secret-free failure messages, success-ledger deduplication, and preserved
  reports after delivery failures.
- Standalone offline reporting, validation before inference, automatic evaluation
  report generation, and slow-drift CI exit codes.

Reports were generated from existing real evaluation records, without repeating
inference:

| Source run | Cases | Report |
| --- | --- | --- |
| `357cddd5-289d-4c24-8320-e50c483eb344` | 100 | `artifacts/reports/357cddd5-289d-4c24-8320-e50c483eb344.html` |
| `23527fed-1f4a-4668-ba40-179fa8061b28` | 4 | `artifacts/smoke-reports/23527fed-1f4a-4668-ba40-179fa8061b28.html` |

The 100-case result was already present when Phase 4 started. It reports 100/100
passed and has no earlier compatible full baseline. The smoke report resolves
its original stored baseline and includes both real smoke runs in the trend.
Neither history has seven compatible runs yet, so both correctly report
`insufficient_history`. Threshold/drift and regression-table rendering were
verified using controlled test histories, not fabricated real model results.

An installed-CLI Slack dry run against the full record succeeded and generated
Block Kit JSON with PASS, 100 evaluated cases, category accuracy, timestamp,
model/prompt, and a localhost full-report URL. No Slack message was sent.
`SLACK_WEBHOOK_URL` and `REPORT_BASE_URL` are not configured in the user's environment
or `.env`; `.env.example` now documents both. Real delivery and report hosting
remain to be configured by the user. HTTP behavior is verified with mocks, not
against an actual Slack workspace. The reports were not published externally.

## Phase 5 CI and container verification — December 25, 2026

The complete offline suite passes **263 tests**, including 28 new checks for CI
pair planning/execution and configuration overrides. Lint and formatting pass.
The workflow passed official `actionlint` 1.7.12. Its downloaded release archive
was checked against the official published checksum before running the validator.
Pinned action commits were resolved and their Node 24 metadata checked against
official GitHub repositories:

| Action | Release | Commit |
| --- | --- | --- |
| `actions/checkout` | v7.0.1 | `3d3c42e5aac5ba805825da76410c181273ba90b1` |
| `actions/upload-artifact` | v7.0.2 | `cf430e030ddbb5b0abf93d22962f4752f3646cd9` |
| `actions/github-script` | v9.0.0 | `3a2844b7e9c422d3c10d287c895573f7108da1b3` |

New behavior verified with mocked provider HTTP requests:

- An edited prompt uses its prior target-branch version; a new version uses the
  configured active baseline. Judge revisions hold the same proposed judge on
  both sides and explicitly do not claim calibration.
- Fresh 100-case baseline and candidate evaluations produce 400 successful
  completion requests, reports, paired deltas, and machine/Markdown CI summaries.
- A 4 pp drop warns without failing; exactly 8 pp remains warning; 9 pp returns 3.
  Request/judge/output failures return 1, including a failed fresh baseline.
- Multiple new prompts reuse an identical baseline within the job. No cross-PR
  result cache or local preexisting database is needed.
- Invalid/deleted YAML and symlinks are rejected; non-YAML prompt notes do not
  trigger inference. CI does not send Slack, even with webhook environment values.
- Runtime threshold/config-path overrides are validated, including nonfinite,
  empty/invalid numeric values and explicit CLI precedence.
- Workflow structure preserves evidence/comment publication before the final gate,
  uses a target-branch checkout, pinned actions, and a stable required-check name.

An actual project wheel was built with `pip wheel --no-deps`, installed into an
isolated temporary location, and checked for the CI/config modules and bundled
`templates/report.css`. The wheel contained no `.env` or SQLite history. Imports
were verified to come from that installed wheel, not the editable source checkout.
All **263 tests** also passed against the installed package and an isolated copy
of the Docker test-stage inputs; lint/format checks passed on that copy too.

**Actual Docker image build/run remains unverified on this host.** Docker and a
Docker daemon/socket are absent. The installed Podman failed to establish a usable
rootless user namespace because this account lacks the required host mapping/setup,
including a check outside the sandbox with task-specific temporary directories.
No host daemon, privileged runtime, or account mapping was installed. The GitHub
workflow explicitly builds the test target and runtime image and validates the
packaged dataset, so those checks will run once the workflow is published.

The selected repository is `https://github.com/MelihM29/Model-Regression-Detection`.
Its public metadata reported an empty repository with default branch `main`.
The project was initialized locally on `main` with this URL as `origin`; ignored
`.env`, `.venv`, and `artifacts` were checked. No credentials were printed or staged.
GitHub CLI/token access was absent and a GitHub connection was requested. No files,
PR comments, Actions secrets, branch rules, or workflow runs were created remotely.
Authentication and repository activation remain required. No live university
completion requests or Slack messages were made during Phase 5.

## GitHub activation — December 25, 2026

After the user completed GitHub CLI device authentication as `MelihM29`, the
implementation was pushed to `main` as commit
`ef5973681a6d31a42546cbdce2940a337a4b1eef`. This supersedes the earlier unpublished
status above. The Actions secret name `MLCLOUD_API_KEY` and variables
`MLCLOUD_MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1017` and
`MLCLOUD_ALLOW_INSECURE=true` were verified without retrieving or printing secret
values. Tracked files were checked against locally configured credentials;
`.env`, `.venv`, and generated artifacts were excluded.

[PR #1](https://github.com/MelihM29/Model-Regression-Detection/pull/1) adds prompt
maintenance documentation. Its first
[workflow run](https://github.com/MelihM29/Model-Regression-Detection/actions/runs/51695371191)
completed successfully on GitHub-hosted Ubuntu runners:

- Both test and runtime Docker images built successfully. All 263 tests passed
  inside the test build; lint and formatting passed. The runtime image validated
  the packaged 100-case dataset, with human reviews correctly marked pending.
- The target-branch evaluator image ran against the proposed prompt directory.
  The documentation-only change produced PASS with zero evaluations, as designed.
- The `llm-regression-reports` artifact was uploaded and downloaded for inspection.
  It contained `index.html`, `summary.json`, and `summary.md`; the JSON recorded
  the correct baseline/candidate commit SHAs, no errors, and no model evaluations.
- The GitHub Actions bot posted a PASS summary and artifact download link on the
  PR. Both jobs, **Offline tests and image** and **LLM regression gate**, succeeded.
- Branch protection was configured and read back for `main`: the required check
  is **LLM regression gate**, restricted to the GitHub Actions app (ID 15368), with
  strict/up-to-date checks and enforcement for administrators. Force pushes and
  branch deletion are disabled; no additional human approval requirement was added.

This verifies the actual container/runtime and CI reporting integration. It does
not verify live university inference from a GitHub runner or measure model quality.
No live model requests or Slack notifications were sent during activation.
