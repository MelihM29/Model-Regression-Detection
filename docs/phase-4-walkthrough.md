# Phase 4: HTML reports, Slack alerts, and slow drift

Phase 4 builds on saved Phase 3 evaluations. HTML generation and drift analysis
use local data and make no LLM requests. There are no additional dependencies.

## Open your existing report

A report was generated from the existing 100-case run:

```text
artifacts/reports/357cddd5-289d-4c24-8320-e50c483eb344.html
```

Open the file directly in a browser. It contains inline CSS and SVG and works
without an internet connection. The report for the two real smoke runs is at:

```text
artifacts/smoke-reports/23527fed-1f4a-4668-ba40-179fa8061b28.html
```

The full run has no earlier compatible full baseline. The smoke report compares
`v1.1.0` against the stored `v1.0.0` run. Both smoke runs passed 4/4 cases, so the
regression table is empty. Neither history contains seven runs yet; drift is
correctly reported as `insufficient_history`.

## Automatic reports for new evaluations

From the project directory:

```bash
source .venv/bin/activate
model-regression --insecure evaluate
```

Keep the explicit university TLS exception only while needed. It has no effect
on Slack: Slack always uses certificate verification and never follows redirects.

After an evaluation completes, including one with recorded per-case errors:

1. Its existing immutable JSON record and SQLite rows are saved.
2. A standalone HTML diff report is generated.
3. A reporting manifest records baseline, configuration, status, drift window,
   exact history IDs, and optional hosted report URL.
4. If explicitly requested, a Slack notification is sent or previewed.

Defaults for normal runs:

```text
artifacts/reports/<RUN_ID>.html
artifacts/reports/<RUN_ID>.report.json
```

For an alternative `--output-dir`, the default reports directory is its sibling
`reports/`. Override it with `--report-dir PATH`.

The JSON console output adds `html_report`, `report_status`, `report_url`, `drift`,
and `notification_status`. Inference progress stays on standard error.

## Regenerate a saved run without calling the model

```bash
model-regression history
model-regression report RUN_ID
```

Use a separate history and output directory for smoke checks:

```bash
model-regression report 23527fed-1f4a-4668-ba40-179fa8061b28 \
  --database artifacts/smoke-evaluations.sqlite \
  --report-dir artifacts/smoke-reports
```

`report` needs no university API key. It uses the run's stored baseline when
available, or its latest compatible predecessor. You can explicitly choose a
compatible baseline with `--baseline UUID`. Regenerating a report updates the
HTML/manifest, not the underlying evaluation record or its original comparison.
Incompatible baseline selections fail before writing a report.

The report includes:

- Prompt version/fingerprint, model, judge model, run ID, UTC timestamps, dataset,
  selected case count, baseline, pass rule, runtime, and TLS setting.
- Current versus baseline pass rate, category accuracy, mean summary score, and
  counts of regressions/improvements.
- Category accuracy comparisons and the paired statistical test from Phase 3.
- Every pass-to-fail case, with email/reference and baseline/candidate outputs
  side by side, raw classifier output, score, reason, latency, tokens, and errors.
- An inline SVG chart of pass rate, category accuracy, and the rolling mean over
  the last N compatible runs. Hover over points for details; the data table also
  gives timestamps, prompt/model, summary scores, and execution-error counts.
- Slow-drift state, threshold, and the current rolling mean.

Charts use chronological run order with equal spacing, not elapsed-time spacing.
Older warmup runs are fetched so even the first visible point can have a complete
moving average. A single-run chart shows a point; it does not invent a baseline.

Email text, model output, explanations, and metadata are HTML-escaped. Reports
load no external scripts/fonts or chart libraries. They include customer email
content, so host real-data reports only where the intended readers have access.

## Configure the rolling quality monitor

[config/reporting.v1.json](../config/reporting.v1.json):

```json
{
  "trend_runs": 20,
  "drift_window": 7,
  "drift_threshold": 0.90
}
```

Use `--report-config PATH` with either `evaluate` or `report` to change settings.
The threshold is an absolute **pass rate**, so `0.90` means 90%. The monitored
score is the Phase 3 pass rule: valid output, correct category, and summary score
at least the configured minimum. Each run has equal weight.

A complete window includes the current run and its compatible predecessors.
Dataset fingerprint, case selection, judge, pass rule, engine, endpoint, and TLS
mode must match. Incompatible, future, or duplicate runs are not pooled. Fewer
than seven runs produce `insufficient_history`, not a partial moving average.
A value exactly equal to the threshold is healthy; only a lower mean triggers.

Example with 100 cases in each run:

| Run | Pass rate | Per-run decline |
| --- | --- | --- |
| 1 | 94% | No baseline |
| 2 | 92% | 2 pp |
| 3 | 90% | 2 pp |
| 4 | 88% | 2 pp |
| 5 | 86% | 2 pp |
| 6 | 84% | 2 pp |
| 7 | 82% | 2 pp |

No individual decline exceeds the 3 pp warning threshold. The seven-run mean is
**88%**, below 90%, so the report status becomes `warn` and the Slack headline
includes **Slow drift**.

Monitor states:

| State | Meaning |
| --- | --- |
| `insufficient_history` | Not enough compatible runs for a complete window |
| `healthy` | Complete window with mean at or above the minimum |
| `slow_drift` | Mean below the minimum with no per-run warning/critical in the window |
| `covered_by_alert` | Mean below the minimum, but a per-run regression alert already occurred |
| `data_errors` | Request/judge errors in the window prevent a quality-drift claim |

Per-run warnings refer to the saved comparison severity, using that run's original
baseline and regression thresholds; report configuration does not silently rewrite
historical scoring. Changing the report threshold recalculates the rolling monitor.
Slow drift is sustained low evaluation quality, not a statistical test of input
feature distributions or proof of a downward trend. Synthetic reference quality
and judge bias still limit what can be inferred.

## Wire Slack to your channel

Slack incoming webhooks accept a JSON POST and support Block Kit layouts. Follow
[Slack's official incoming-webhook guide](https://docs.slack.dev/messaging/sending-messages-using-incoming-webhooks/):
create/select an app, enable **Incoming Webhooks**, choose **Add New Webhook to
Workspace**, and authorize the intended channel. The webhook URL is a secret.

Fill these fields in your local `.env` (the template has been updated):

```dotenv
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/YOUR/CHANNEL/SECRET
REPORT_BASE_URL=https://your-report-host.example/evaluations
```

Use your real values. `REPORT_BASE_URL` is the directory where you host the HTML
files; the application appends `/<RUN_ID>.html`. Upload or serve those generated
files through your chosen hosting/CI workflow. Creating a local HTML file does
not publish it, and configuring a URL does not verify that it is reachable.
Automatic report hosting is outside this phase.

To preview the exact Slack payload without a webhook, inference, or Slack post:

```bash
model-regression report 357cddd5-289d-4c24-8320-e50c483eb344 \
  --slack-dry-run --report-base-url http://localhost:8000
```

For local browser preview, run this separately:

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory artifacts/reports
```

A localhost URL is for local preview; other Slack users cannot use it to access
your computer. Use your actual hosted URL for real notifications.

Explicitly send a notification for a stored run:

```bash
model-regression report RUN_ID --slack
```

Or enable it on a new evaluation:

```bash
model-regression --insecure evaluate --slack
```

`--report-base-url URL` overrides `REPORT_BASE_URL`. Exported environment variables
continue to take precedence over `.env`. Real sending requires both the webhook
and report URL, validated before inference. Merely storing a webhook does not send
messages: `--slack` is required. `--slack` and `--slack-dry-run` are mutually exclusive.

The structured message contains:

- **PASS / WARN / FAIL**.
- Regressions, baseline/current pass rates and delta, category accuracy, improvements,
  case count, and execution-error count.
- Prompt version, model, run ID, timestamp, and a button linking to the HTML report.
- Slow-drift mean/threshold when applicable.

Customer emails and raw model outputs stay in the report, not in Slack messages.
Dynamic model/prompt text uses Slack `plain_text` fields. Webhook URLs are never
included in payloads, reports, manifests, console output, or database records.
Slack controls the destination channel through the webhook configuration.

Statuses are:

| Report status | Trigger |
| --- | --- |
| `fail` | Current classifier/judge/output error or critical overall regression |
| `warn` | Overall regression warning or an active slow-drift warning |
| `pass` | Neither of the above; includes a first compatible run with no baseline |

When enabled, one notification is attempted per run, including PASS, rather than
only on deterioration. A successful delivery is recorded by run ID and hashed
webhook target to suppress subsequent sends to the same target. This suppresses
repeated delivery of that run even if its report is regenerated. Separate active
slow-drift runs still produce individual WARN notifications. There is no recovery
notification or periodic scheduling in this phase.

## Failures and CI behavior

Slack requests use a ten-second timeout, verified TLS, no redirects, and no
automatic retries. Success requires HTTP 200 and Slack's `ok` response. Rejected
responses report only their HTTP status, not response bodies or the secret URL.
A timeout is explicitly described as uncertain delivery: check the channel before
manually retrying, because Slack may have received it.

The evaluation and HTML report survive a notification failure. CLI output shows
`notification_status: error` with a sanitized explanation and returns exit code 1.
Delivery-history failures also return 1, making uncertainty visible. Successful
send records suppress ordinary sequential duplicates, but this is not exactly-once
delivery across concurrent processes or a crash between Slack acceptance and the
SQLite insert. No automatic replay is performed.

`evaluate --fail-on warning` now also returns 3 for slow drift. The default
`--fail-on critical` preserves warning-only behavior. Existing Phase 3 exit codes
continue to apply. The standalone `report` command returns 0 when generation and
any requested delivery succeed, even if it is rendering an archived FAIL result;
it returns 1 for configuration, rendering, or delivery errors.

HTML and report metadata are derived artifacts and can be regenerated. SQLite and
JSON evaluation records remain the source data. If HTML output fails after the
run was saved, rerun `report RUN_ID` to recover without repeating inference.

## Implementation map

| File | Responsibility |
| --- | --- |
| `report_models.py` | Validated reporting config and drift results |
| `drift.py` | Compatible-window moving average and monitoring states |
| `reporting.py` | Baseline selection, history, status, report URL, manifest |
| `diff_report.py` | Escaped HTML, side-by-side case diffs, SVG trends |
| `templates/report.css` | Packaged inline report styling |
| `slack_alerts.py` | Block Kit payload and sanitized HTTP delivery |
| `report_cli.py` | Report commands, preflight validation, previews, delivery |
| `run_store.py` | Compatible history queries and Slack delivery ledger |

No new LLM requests were needed to verify this layer. Tests cover generated HTML,
malicious content, complete/partial rolling windows, gradual degradation without
single-run alerts, historical isolation, mocked Slack HTTP responses/timeouts,
secret handling, deduplication, and CLI integration. Real Slack delivery still
requires the user's webhook and a reachable hosted report URL.
