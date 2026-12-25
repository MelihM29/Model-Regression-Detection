# Portfolio demonstration

This runbook demonstrates the existing system; it does not record a video or
claim that a live demonstration has already been performed. Run commands from
the repository root. Prepare the real evaluations before presenting: model
requests can take longer than a three-minute walkthrough.

## Preparation

Activate the existing environment with `source .venv/bin/activate`. Your `.env`
must contain the university API key and a currently accessible model ID. Confirm
access with `model-regression models`. If the previously accepted certificate
exception is still necessary, use `model-regression --insecure models` and place
`--insecure` before `evaluate` in **both** evaluation commands below. Keep the
same TLS setting, model, dataset, judge, and scoring configuration for both runs.

The commands use a separate SQLite database and output directory, preserving
your usual evaluation history. Choose another directory for a fresh rehearsal
if this directory already contains previous demo runs. Each full evaluation
normally makes 100 classifier and 100 judge requests: approximately 400 requests
for this baseline/candidate pair.

```bash
mkdir -p artifacts/portfolio-demo
model-regression evaluate \
  --prompt prompts/v1.0.0.yaml \
  --database artifacts/portfolio-demo/evaluations.sqlite \
  --output-dir artifacts/portfolio-demo/runs \
  --report-dir artifacts/portfolio-demo/reports \
  > artifacts/portfolio-demo/baseline.json
```

Check that this exits successfully and has no classifier/judge errors. Extract
its real run ID; do not type a made-up ID:

```bash
baseline_run_id=$(python -c 'import json; print(json.load(open("artifacts/portfolio-demo/baseline.json"))["run_id"])')
```

## Introduce a controlled regression

The intentionally bad candidate is saved as `prompts/v2.0.0.yaml`. It keeps
valid JSON and factual summary instructions but forces all categories to `general`.
This is fault injection to demonstrate detection, not a proposed product improvement.
Validate it without making model requests:

```bash
model-regression validate-prompt prompts/v2.0.0.yaml
```

Run the candidate against the explicit baseline:

```bash
model-regression evaluate \
  --prompt prompts/v2.0.0.yaml \
  --baseline "$baseline_run_id" \
  --database artifacts/portfolio-demo/evaluations.sqlite \
  --output-dir artifacts/portfolio-demo/runs \
  --report-dir artifacts/portfolio-demo/reports \
  > artifacts/portfolio-demo/candidate.json
```

Exit code **3** means the critical quality gate fired; the results and report are
still written. Exit code **1** means an execution/notification error: investigate
it instead of presenting it as quality degradation. Inspect the actual results;
the model's compliance with the injected fault and exact scores are not guaranteed.
If the model follows the forced category, category accuracy cannot exceed 25%
on the balanced dataset, so a healthy baseline should show a large decline.

```bash
candidate_run_id=$(python -c 'import json; print(json.load(open("artifacts/portfolio-demo/candidate.json"))["run_id"])')
model-regression compare "$baseline_run_id" "$candidate_run_id" \
  --database artifacts/portfolio-demo/evaluations.sqlite
```

## Open the report and demonstrate Slack

In a second terminal, start a local report server:

```bash
python -m http.server 8000 --bind 127.0.0.1 \
  --directory artifacts/portfolio-demo/reports
```

Open `http://localhost:8000/` and select the candidate run's HTML file. Show the
baseline/current scorecard, per-category changes, and a regressed email with the
old and new outputs side by side. Explain the latency and token metrics. Two
runs are enough for a comparison; they are insufficient for the seven-run drift
window. Do not present an unpopulated drift window as detected drift.

This server must run on the same computer as the browser. If evaluations run on
the university host, forward port 8000 over SSH to your laptop or copy the report
directory to your laptop and serve it there. Stop the server with Ctrl+C afterward.

Preview the Slack payload without posting anything:

```bash
model-regression report "$candidate_run_id" \
  --database artifacts/portfolio-demo/evaluations.sqlite \
  --report-dir artifacts/portfolio-demo/reports \
  --report-base-url http://localhost:8000 \
  --slack-dry-run
```

For an actual message, configure `SLACK_WEBHOOK_URL` in the ignored `.env` for
your intended demo channel, then repeat the command using **`--slack`** instead
of `--slack-dry-run`. The explicit URL means you can leave `REPORT_BASE_URL` empty.
The message shows real run status, regression counts, and a report link. Localhost
is appropriate only for a personal demonstration: other people cannot reach your
computer through that URL. For a shared demonstration, host the HTML directory
at a reachable HTTPS address and use it as `--report-base-url` instead.

Report generation and Slack delivery reuse stored results and make no new model
requests. Delivery is deduplicated per run/webhook; rehearse with the dry run and
send once for the real demonstration. Do not show your `.env` or webhook URL on screen.

## Optional: demonstrate the GitHub merge gate

Running the local CLI does not trigger GitHub Actions. This demonstration branch
adds `prompts/v2.0.0.yaml` relative to `main`. Commit the prepared files, push the
branch, and open a PR against `main` to trigger CI. Include the documentation so
its new links resolve; do not commit generated artifacts or `.env`.
Do not merge the intentionally degraded prompt.

If this demo prompt is already present on your target branch in a future rehearsal,
a documentation-only PR will not evaluate it again. Make an actual YAML change in
a separate demo branch to trigger a fresh comparison.

The PR starts offline/container checks and fresh baseline/candidate inference
(normally another 400 requests for one classifier change). Open **Checks → LLM
regression gate**, the bot's summary comment, and the downloadable
`llm-regression-reports` artifact. Extract the artifact and open `index.html`.
A critical regression should fail the required check and block merging.
Close the demonstration PR afterward.

The current GitHub workflow posts PR comments and artifacts; it does **not** send
Slack alerts. Show the local stored-run Slack command as a separate notification
step. A successful documentation-only CI run proves wiring, not live inference;
a YAML-changing PR also tests whether a GitHub runner can reach the university API.

## Three-minute presentation outline

- **0:00–0:25:** Explain the support classifier and the risk of behavior changing
  while JSON validation still passes. Disclose the synthetic, unreviewed benchmark.
- **0:25–0:50:** Show the baseline prompt and injected category change.
- **0:50–1:20:** Show the actual evaluation command, completed run IDs, and decline.
  Prepare requests beforehand or explicitly skip waiting time in a recording.
- **1:20–2:10:** Open the diff report and explain one concrete regressed email.
- **2:10–2:35:** Send the stored-run Slack alert and open its report link.
- **2:35–3:00:** Show a prepared failed PR check, or explain the merge gate if
  you only ran locally. Explain why rolling drift needs persistent history.
