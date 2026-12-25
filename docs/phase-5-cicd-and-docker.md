# Phase 5: CI gate and container packaging

Repository: [MelihM29/Model-Regression-Detection](https://github.com/MelihM29/Model-Regression-Detection).
Activation uses the Actions secret/variables and required status-check rule
described below. The evaluator is published as the project at the repository root.

## What CI/CD means for this project

**Continuous integration (CI)** means running checks whenever someone proposes a
change. A pull request (PR) proposes merging one branch into another. Our workflow
checks whether prompt changes make the classifier worse before that merge.

**Continuous delivery/deployment (CD)** concerns preparing or releasing software
to an environment. This phase packages the evaluator in a Docker image. The
workflow ends with evaluated artifacts and a merge decision; deployment to a live
service is a separate integration.

```mermaid
flowchart TD
    A[Pull request] --> B[Offline tests and Docker image validation]
    B --> C{Prompt files changed?}
    C -->|No| D[Finish without model requests]
    C -->|Yes| E[Build evaluator from target branch]
    E --> F[Evaluate target prompt on all 100 cases]
    F --> G[Evaluate proposed prompt with the same data and judge]
    G --> H[Save HTML diffs and comment on the PR]
    H --> I{Critical regression or execution error?}
    I -->|Yes| J[Fail required check]
    I -->|No| K[Pass check, keeping warnings visible]
```

The expensive evaluation is filtered inside the workflow. The workflow itself
creates the named check for every PR. GitHub documents that path-filtered workflows
can leave required checks pending, so unrelated PRs need a successful lightweight
result rather than an absent check.

## How the workflow makes a comparison

A GitHub runner is a temporary computer. Your local SQLite history is not present
there. A runner that only evaluated the proposed prompt could treat it as the first
run and never detect any regression.

`model-regression ci` solves this with a fresh pair:

- **Edited existing classifier:** baseline is that same file at the target commit.
- **New classifier version:** baseline is the configured active prompt, currently
  `prompts/v1.0.0.yaml`.
- **Candidate:** proposed prompt file from the PR.
- **Scoring:** same model, dataset, judge prompt/model, and summary pass rule on both
  sides. The target branch supplies the evaluator, reference data, and policy.

One normal pair needs 400 completion calls: 100 classifier + 100 judge calls for
baseline, then the same for candidate. A shared baseline is reused when several
new prompts use the same baseline/judge. Calls use bounded concurrency, not one
unlimited request per case. Temperature zero still permits provider variation.

There is no historical-results cache shared across PRs. That avoids missing,
stale, incompatible, or PR-supplied baselines. It also means the CI chart covers
this job's runs, not months of production history. Keep a persistent local or
service-operated history for the Phase 4 long-term quality monitor. The CI gate
uses paired regression severity; experiment batches are not treated as a production
drift time series.

Judge revisions named `judge.*.yaml` use the proposed judge for both sides. A
judge-only change therefore checks that evaluation works under the new rubric;
it is not a measurement of judge accuracy. That requires a separate set of human
ratings. Versioned YAML deletions are rejected; retain previous versions.

## What fails the PR check

The gate checks overall **pass-rate decline in percentage points**:

| Result | Example | Exit code | Default merge check |
| --- | --- | --- | --- |
| PASS | 96% → 95% | 0 | Success |
| WARN | 96% → 92% | 0 | Success with warning in report/comment |
| FAIL | 96% → 87% | 3 | Failure |
| ERROR | Baseline timeout, malformed output, or judge failure | 1 | Failure |

A case passes with a correct category and a summary score at least 4/5. Declines
must strictly exceed 3 pp for warning or 8 pp for critical. Exactly 8 pp remains a
warning. These are configurable operational rules; the statistical test is a
separate field.

HTML and raw results are uploaded before the final gate applies the exit code.
The workflow creates or updates one summary comment, with the pass rates, delta,
regression count, logs, and artifact download. Critical cases appear side by side
in the HTML diff. If preflight/build fails before evaluation, the comment reports
ERROR and points to logs rather than inventing a report.

The artifact is named `llm-regression-reports` and is retained for seven days.
Download it from the PR comment or Actions run, extract it, and open `index.html`.
This works with `REPORT_BASE_URL` empty: a GitHub artifact is a downloadable package,
not a publicly hosted HTML site. CI does not send Slack messages. Normal local or
container `evaluate --slack` remains available with a configured hosted report URL.

## GitHub activation

The selected repository was activated on December 25, 2026. The implementation
is on `main`; the university Actions secret and model variable are configured.
`main` requires an up-to-date branch and a successful **LLM regression gate**
check, including for administrators. [PR #1](https://github.com/MelihM29/Model-Regression-Detection/pull/1)
verified Docker builds, offline tests, artifact publication, and the bot comment
with a documentation-only prompt-directory change. No inference was needed.
The checklist below describes the setup for another repository or a reset.

The project directory must be the repository root so `.github/workflows/` is in
the correct location. The local Git remote is
`https://github.com/MelihM29/Model-Regression-Detection.git`.

1. Put the implementation on the repository's default branch before opening the
   first prompt-change PR. This bootstrap is necessary because the live evaluator
   intentionally comes from the target branch.
2. In **Settings → Secrets and variables → Actions**, create the repository secret
   `MLCLOUD_API_KEY` using your university virtual key.
3. Create the variable `MLCLOUD_MODEL` with the exact ID configured in your local
   `.env`. Optionally set `MLCLOUD_JUDGE_MODEL` to a separate fixed judge model.
4. If the certificate exception is still necessary and accepted for the intended
   endpoint, set `MLCLOUD_ALLOW_INSECURE` to `true`. It defaults to `false`.
5. Open a PR changing a classifier prompt. In the PR's **Checks** tab, inspect
   **LLM regression gate**. The report download appears in the summary comment.
6. Configure a branch protection rule/ruleset for the target branch requiring
   **LLM regression gate** to pass. Require the branch to be up to date before
   merging so the current target commit has been evaluated.

A failed check only blocks merge when a repository rule requires it. This cannot
be enabled by placing a YAML file on disk alone. Repository ownership/admin access
may be needed for secrets and rules. No password or personal token is needed in
chat; provide the repository URL to identify the destination.

The workflow requires `contents: read` and, for the comment job, `pull-requests:
write`. Repository/organization policies must permit that comment permission.
Official actions are pinned to verified commit SHAs; current versions use Node 24.
The workflow uses `pull_request` and does not run proposed Python code in the live
job with the university secret. Fork PRs normally have no secret/write-token access,
so a prompt-changing fork fails explicitly. After reviewing its changes, put them
on a trusted repository branch to run live inference.

The default runner is `ubuntu-24.04`, which must reach the university endpoint.
External access was not tested here. If university networking requires a dedicated
runner, set `MLCLOUD_RUNNER` to its label and use it only with trusted repositories.
No self-hosted runner or network access was provisioned during this phase.

## Docker concepts

A **Dockerfile** is a recipe for a software environment. Building it creates an
**image** containing the Python application, its dependencies, prompts, reference
emails, and report code. A **container** is an executing instance of that image.
The evaluator still calls the university API; the image does not contain DeepSeek
weights and does not need a local GPU.

Our Dockerfile has three stages:

| Stage | Contents / purpose |
| --- | --- |
| `builder` | Creates `/opt/venv`, installs pinned runtime dependencies, and installs the project as a package |
| `test` | Adds pytest/Ruff and test inputs, then runs the offline suite and formatting/lint checks |
| `runtime` | Copies the installed application and runtime data into the final image, runs as UID/GID 10001 |

The default final stage is `runtime`. `--target test` explicitly selects the test
stage. Secrets and local history are excluded by an allowlist `.dockerignore`;
credentials are supplied when a container runs. The report CSS is part of the
installed wheel, which was built and checked separately in this workspace.

The Python base tag and package-build tooling may move upstream. Dependency pins
make upgrades deliberate, but this recipe is not a guarantee of byte-identical
images. A digest/build-tool pinning policy can be added if release requirements
need that stronger guarantee.

## Build and run commands

Run these on a machine with a working Docker installation, from the project root:

```bash
docker build --target test --tag model-regression:test .
docker build --tag model-regression:local .
```

`docker build` reads the Dockerfile. The tag is a local name for the resulting
image. The dot selects the current directory as build context.

For Linux bind-mount access:

```bash
mkdir -p artifacts
docker run --rm --user "$(id -u):$(id -g)" --env-file .env \
  --mount "type=bind,source=$PWD/artifacts,target=/app/artifacts" \
  model-regression:local --insecure evaluate
```

- `--rm` removes the stopped container after the command finishes.
- `--user` uses your host UID/GID so generated files in the bind mount stay writable.
- `--env-file .env` passes the existing configuration into the process.
- `--mount` connects the host `artifacts/` directory to the container's output
  directory, preserving the SQLite baseline and reports after container removal.
- `model-regression:local` selects the image you built.
- `--insecure evaluate` becomes arguments to the `model-regression` entrypoint.
  Omit `--insecure` once the university certificate is valid.

The command returns after the batch evaluation; it does not start a web server.
A report generated in the bind mount is readable from the host as before.

Override numeric policy at runtime without rebuilding:

```bash
docker run --rm --user "$(id -u):$(id -g)" --env-file .env \
  --env EVAL_WARNING_DELTA=0.02 --env EVAL_CRITICAL_DELTA=0.06 \
  --mount "type=bind,source=$PWD/artifacts,target=/app/artifacts" \
  model-regression:local --insecure evaluate
```

Alternatively, mount JSON configs read-only and select them with `EVAL_CONFIG_PATH`
and `REPORT_CONFIG_PATH`. The fields and environment names are documented in the
[operations policy table](operations.md#scoring-and-threshold-policy).

Docker is absent on the current university host. Its installed Podman cannot
initialize a usable rootless user namespace under the current account/host setup,
including a check outside the sandbox with task-specific temporary directories.
No privileged container daemon or host configuration was installed/modified. Thus
an actual container build was not executed here. The GitHub workflow includes both
the image test stage and runtime dataset validation as executable checks.

## Verification boundaries

Local verification covers offline tests, fresh baseline/candidate orchestration,
critical and warning exit codes, request failures, multiple prompt revisions,
validated environment overrides, official `actionlint` validation, and an actual
built/installed Python wheel including CSS. The test-stage file layout was also
checked using the installed wheel and an isolated copy of the container inputs.

The first [GitHub workflow run](https://github.com/MelihM29/Model-Regression-Detection/actions/runs/51695371191)
successfully built both Docker targets, passed 263 tests inside the test image,
validated the packaged dataset in the runtime image, and ran the trusted evaluator
container. It uploaded `index.html`, `summary.json`, and `summary.md` and posted a
PASS comment on the PR. The documentation-only change intentionally made no model
requests; university endpoint connectivity and live quality evaluation from a
GitHub runner remain unverified. Existing Phase 4 real reports remain in
`artifacts/` and are excluded from images and version control.

Sources: [GitHub workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax),
[GitHub secure workflow guidance](https://docs.github.com/en/actions/reference/security/secure-use),
[protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches),
[Docker build practices](https://docs.docker.com/build/building/best-practices/).
