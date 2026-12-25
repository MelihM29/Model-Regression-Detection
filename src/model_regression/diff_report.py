"""Standalone, escaped HTML diff reports with an inline SVG trend chart."""

import html
import json
from importlib.resources import files
from pathlib import Path
from statistics import mean

from model_regression.drift import pass_rate
from model_regression.errors import ReportingError
from model_regression.eval_models import CaseResult, EvalRun
from model_regression.reporting import ReportContext, write_manifest


def _report_css() -> str:
    return files("model_regression").joinpath("templates/report.css").read_text(encoding="utf-8")


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def percent(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def average_summary(run: EvalRun | None) -> float | None:
    scores = [r.verdict.score for r in run.results if r.verdict] if run else []
    return mean(scores) if scores else None


def accuracy(run: EvalRun) -> float:
    return sum(r.category_match for r in run.results) / len(run.results)


def trend_chart(context: ReportContext) -> str:
    all_runs = context.history
    runs = all_runs[-context.config.trend_runs :]
    offset = len(all_runs) - len(runs)
    width, height, left, top = 1000, 300, 65, 24
    plot_w, plot_h = width - 95, height - 76

    def x(i: int) -> float:
        return left + (plot_w * i / (len(runs) - 1) if len(runs) > 1 else plot_w / 2)

    def y(value: float) -> float:
        return top + plot_h * (1 - value)

    parts = [
        '<svg viewBox="0 0 1000 300" role="img" aria-labelledby="trend-title trend-desc">',
        '<title id="trend-title">Quality over compatible evaluation runs</title>',
        '<desc id="trend-desc">Pass rate, category accuracy, and rolling mean. '
        "Horizontal axis: chronological run sequence. Vertical axis: percent.</desc>",
    ]
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(
            f'<line x1="{left}" x2="970" y1="{y(tick):.2f}" y2="{y(tick):.2f}" stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="52" y="{y(tick) + 4:.2f}" text-anchor="end" '
            f'fill="#64748b" font-size="12">{100 * tick:.0f}%</text>'
        )
    threshold = context.config.drift_threshold
    parts.append(
        f'<line x1="{left}" x2="970" y1="{y(threshold):.2f}" '
        f'y2="{y(threshold):.2f}" stroke="#d97706" stroke-dasharray="3 6"/>'
    )
    rolling = []
    for i in range(len(runs)):
        end = offset + i + 1
        window = all_runs[max(0, end - context.config.drift_window) : end]
        rolling.append(
            mean(pass_rate(r) for r in window)
            if len(window) == context.config.drift_window
            else None
        )
    series = [
        ("Category accuracy", "#6366f1", [accuracy(r) for r in runs]),
        ("Pass rate", "#0f766e", [pass_rate(r) for r in runs]),
        (f"{context.config.drift_window}-run moving average", "#d97706", rolling),
    ]
    for label, color, values in series:
        points = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(values) if v is not None)
        if points:
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>'
            )
        for i, value in enumerate(values):
            if value is not None:
                title = f"{label}: {percent(value)} · {runs[i].id} · {runs[i].prompt_version}"
                parts.append(
                    f'<circle cx="{x(i):.2f}" cy="{y(value):.2f}" r="4" '
                    f'fill="{color}"><title>{esc(title)}</title></circle>'
                )
    # Keep labels legible with long histories; all exact values are also in the table.
    step = max(1, (len(runs) + 7) // 8)
    for i, run in enumerate(runs):
        if i % step == 0 or i == len(runs) - 1:
            parts.append(
                f'<text x="{x(i):.2f}" y="270" text-anchor="middle" '
                f'fill="#64748b" font-size="12">{esc(run.id[:8])}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def output_cell(result: CaseResult) -> str:
    output = result.output.model_dump() if result.output else None
    rendered = (
        esc(json.dumps(output, ensure_ascii=False, indent=2)) if output else "No valid output"
    )
    score = f"{result.verdict.score}/5" if result.verdict else "not scored"
    tokens = result.classifier.usage.total_tokens if result.classifier else None
    details = (
        f'<pre>{rendered}</pre><p class="muted">Summary: {score} · '
        f"Latency: {result.classifier_latency_seconds:.2f}s · "
        f"Tokens: {tokens if tokens is not None else 'unknown'}</p>"
    )
    if result.verdict:
        details += f"<p>{esc(result.verdict.reason)}</p>"
    for error in (result.classifier_error, result.judge_error):
        if error:
            details += f'<p class="error">{esc(error)}</p>'
    raw = result.classifier.raw_text if result.classifier else None
    details += "<details><summary>Raw classifier output</summary><pre>"
    details += esc(raw) if raw is not None else "No model text returned"
    return details + "</pre></details>"


def render_diff_report(context: ReportContext) -> str:
    run, baseline = context.run, context.baseline
    comparison = run.comparison
    delta = (
        f"{comparison['pass_rate_delta_percentage_points']:+.1f} pp"
        if comparison
        else "First compatible run"
    )
    regressions = comparison["regressions"] if comparison else []
    improvements = comparison["improvements"] if comparison else []
    before = {r.case.id: r for r in baseline.results} if baseline else {}
    after = {r.case.id: r for r in run.results}
    rows = []
    for id_ in regressions:
        case = after[id_].case
        rows.append(
            f"<tr><td><strong>{esc(id_)}</strong><p>{esc(case.input)}</p>"
            f'<p class="muted">Expected: {esc(case.expected_output.category)} · '
            f"{esc(case.expected_difficulty)}</p><p>{esc(case.expected_output.summary)}</p>"
            f'<p class="muted">{esc(case.notes)}</p></td>'
            f"<td>{output_cell(before[id_])}</td><td>{output_cell(after[id_])}</td></tr>"
        )
    regression_body = "".join(rows) or '<tr><td colspan="3">No pass-to-fail regressions.</td></tr>'
    scorecards = []
    summary_now, summary_before = average_summary(run), average_summary(baseline)
    cards = [
        (
            "Pass rate",
            percent(pass_rate(run)),
            percent(pass_rate(baseline)) if baseline else "—",
            delta,
        ),
        (
            "Category accuracy",
            percent(accuracy(run)),
            percent(accuracy(baseline)) if baseline else "—",
            "Exact category match",
        ),
        (
            "Mean summary score",
            f"{summary_now:.2f}/5" if summary_now is not None else "—",
            f"{summary_before:.2f}/5" if summary_before is not None else "—",
            "Successfully judged cases",
        ),
        (
            "Regressions / improvements",
            f"{len(regressions)} / {len(improvements)}",
            "—",
            f"{len(run.results)} cases evaluated",
        ),
    ]
    for label, value, previous, caption in cards:
        scorecards.append(
            f'<article class="card"><p class="label">{esc(label)}</p>'
            f'<div class="value">{esc(value)}</div>'
            f'<p>Baseline: {esc(previous)}</p><p class="muted">{esc(caption)}</p></article>'
        )
    trend_rows = []
    for item in context.history[-context.config.trend_runs :]:
        summary = average_summary(item)
        errors = sum(r.status != "scored" for r in item.results)
        trend_rows.append(
            f"<tr><td>{esc(item.id[:8])}</td><td>{esc(item.finished_at.isoformat())}</td>"
            f"<td>{esc(item.prompt_version)}</td><td>{esc(item.model)}</td>"
            f"<td>{percent(pass_rate(item))}</td><td>{percent(accuracy(item))}</td>"
            f"<td>{f'{summary:.2f}/5' if summary is not None else '—'}</td><td>{errors}</td></tr>"
        )
    per_category = []
    categories = sorted({r.case.expected_output.category for r in run.results})
    for category in categories:
        group = [r for r in run.results if r.case.expected_output.category == category]
        now = sum(r.category_match for r in group) / len(group)
        old = comparison["per_category"][category] if comparison else None
        category_delta = f"{old['delta_percentage_points']:+.1f} pp" if old else "—"
        per_category.append(
            f"<tr><td>{esc(category)}</td><td>{len(group)}</td>"
            f"<td>{percent(old['baseline_accuracy']) if old else '—'}</td><td>{percent(now)}</td>"
            f"<td>{category_delta}</td></tr>"
        )
    drift = context.drift
    drift_messages = {
        "insufficient_history": (
            f"Waiting for {drift.window} compatible runs; {drift.available_runs} available."
        ),
        "healthy": "The moving average meets the configured minimum.",
        "slow_drift": (
            "Slow drift: the moving average is below the minimum, "
            "without a per-run alert in the window."
        ),
        "covered_by_alert": (
            "The average is low; a per-run regression alert already occurred in this window."
        ),
        "data_errors": (
            "The window contains request/judge errors. Check those "
            "before attributing this to quality drift."
        ),
    }
    errors = [r for r in run.results if r.status != "scored"]
    error_rows = (
        "".join(
            f"<li>{esc(r.case.id)}: {esc(r.classifier_error or r.judge_error)}</li>" for r in errors
        )
        or "<li>No classifier or judge errors.</li>"
    )
    provenance = (
        "Synthetic reference dataset; human review is pending."
        if run.synthetic and not run.fully_human_approved
        else (
            "Synthetic reference dataset; selected cases are marked human-approved."
            if run.synthetic
            else "See dataset provenance and review status."
        )
    )
    p_value = (
        f"Exact paired McNemar p = {comparison['statistical_test']['p_value']:.4g}. "
        "Alert thresholds and statistical evidence are separate."
        if comparison
        else "No baseline comparison is available yet."
    )
    baseline_text = (
        f"{baseline.id} · {baseline.prompt_version} · {baseline.model}"
        if baseline
        else "None — this establishes a baseline"
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Evaluation diff · {esc(run.id)}</title>
<style>{_report_css()}</style>
</head>
<body>
<header>
<div class="label" style="color:#92b9c9">MODEL REGRESSION DETECTION</div>
<h1>Evaluation diff report <span class="badge {context.status}">{context.status.upper()}</span>
</h1>
<p>{esc(run.prompt_version)} · {esc(run.model)} · {esc(run.finished_at.isoformat())}</p>
</header>
<main>
<div class="banner">{esc(provenance)}</div>
<div class="grid">{"".join(scorecards)}</div>
<section>
<h2>Run metadata</h2>
<dl class="metadata">
<div>
<dt>Run ID</dt>
<dd>{esc(run.id)}</dd>
<dt>Prompt version / fingerprint</dt>
<dd>{esc(run.prompt_version)} / {esc(run.prompt_sha256)}</dd>
</div>
<div>
<dt>Model / judge model</dt>
<dd>{esc(run.model)} / {esc(run.judge_model)}</dd>
<dt>Started / finished (UTC)</dt>
<dd>{esc(run.started_at.isoformat())}<br>{esc(run.finished_at.isoformat())}</dd>
</div>
<div>
<dt>Baseline</dt>
<dd>{esc(baseline_text)}</dd>
<dt>Dataset / selection</dt>
<dd>{esc(run.dataset_version)} · {len(run.case_ids)} cases<br>{esc(run.dataset_sha256)}</dd>
</div>
<div>
<dt>Pass rule / regression thresholds</dt>
<dd>Correct category + summary ≥{run.config.summary_pass_score}/5.
Warning &gt;{100 * run.config.warning_delta:g} pp;
critical &gt;{100 * run.config.critical_delta:g} pp.</dd>
<dt>Runtime / TLS verification</dt>
<dd>{run.duration_seconds:.2f}s / {esc(run.verify_tls)}</dd>
</div>
</dl>
<p class="muted">{esc(p_value)}
Reports compare compatible datasets, selections, judges, and pass rules.</p>
</section>
<section>
<h2>Quality trend · last {len(context.history[-context.config.trend_runs :])} compatible runs</h2>
<div class="legend">
<span>
<i class="dot" style="background:#0f766e">
</i>Pass rate</span>
<span>
<i class="dot" style="background:#6366f1">
</i>Category accuracy</span>
<span>
<i class="dot" style="background:#d97706">
</i>{context.config.drift_window}-run mean / dotted minimum</span>
</div>
{trend_chart(context)}
<p class="muted">Runs are equally spaced in chronological order.
Hover over points for details; exact values appear below. Partial windows are not averaged.</p>
<details>
<summary>Trend data</summary>
<div class="scroll">
<table>
<thead>
<tr>
<th>Run</th>
<th>Finished</th>
<th>Prompt</th>
<th>Model</th>
<th>Pass rate</th>
<th>Category accuracy</th>
<th>Summary</th>
<th>Errors</th>
</tr>
</thead>
<tbody>{"".join(trend_rows)}</tbody>
</table>
</div>
</details>
</section>
<section>
<h2>Rolling quality monitor</h2>
<p>
<strong>{esc(drift.state.replace("_", " ").title())}</strong> ·
{esc(drift_messages[drift.state])}</p>
<p>{drift.window}-run mean: <strong>{percent(drift.moving_average)}</strong> ·
Minimum: {percent(drift.threshold)}</p>
<p class="muted">This detects sustained low evaluation pass rates.
It does not test changes in production input distributions.</p>
</section>
<section>
<h2>Category accuracy</h2>
<div class="scroll">
<table>
<thead>
<tr>
<th>Category</th>
<th>Cases</th>
<th>Baseline</th>
<th>Current</th>
<th>Delta</th>
</tr>
</thead>
<tbody>{"".join(per_category)}</tbody>
</table>
</div>
</section>
<section>
<h2>Regressed cases · {len(regressions)}</h2>
<p>Cases that passed the baseline and failed this run.</p>
<div class="scroll">
<table class="diff">
<thead>
<tr>
<th>Email and reference</th>
<th>Baseline output</th>
<th>Current output</th>
</tr>
</thead>
<tbody>{regression_body}</tbody>
</table>
</div>
<h3>Improved case IDs</h3>
<p class="ids">{esc(", ".join(improvements) or "None")}</p>
</section>
<section>
<h2>Execution errors · {len(errors)}</h2>
<ul>{error_rows}</ul>
</section>
<footer>Self-contained local report · no external scripts, fonts, or requests.
All email and model text is escaped.</footer>
</main>
</body>
</html>"""


def write_diff_report(context: ReportContext, directory: str | Path) -> Path:
    # IDs come from stored records; do not allow them to escape the output directory.
    if not context.run.id or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for c in context.run.id
    ):
        raise ReportingError("Run ID cannot be used as a report filename.")
    output = Path(directory) / f"{context.run.id}.html"
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(render_diff_report(context), encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ReportingError("Cannot write the HTML diff report.") from exc
    write_manifest(context, output.with_suffix(".report.json"))
    return output
