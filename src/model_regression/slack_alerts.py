"""Slack incoming webhooks: small structured payloads, strict TLS, no secret logging."""

import hashlib
import re
from typing import Any

import httpx
from pydantic import SecretStr

from model_regression.drift import pass_rate
from model_regression.errors import AlertError
from model_regression.reporting import ReportContext


def validate_webhook(value: str | None) -> SecretStr:
    if not value or not re.fullmatch(
        r"https://hooks\.slack(?:-gov)?\.com/services/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+",
        value.strip(),
    ):
        raise AlertError("Set SLACK_WEBHOOK_URL to a valid Slack incoming webhook HTTPS URL.")
    return SecretStr(value.strip())


def target_fingerprint(webhook: SecretStr) -> str:
    return hashlib.sha256(webhook.get_secret_value().encode()).hexdigest()


def build_slack_payload(context: ReportContext) -> dict[str, Any]:
    if not context.report_url:
        raise AlertError(
            "Set REPORT_BASE_URL to the hosted report directory before sending to Slack."
        )
    run, comparison = context.run, context.run.comparison
    regressions = len(comparison["regressions"]) if comparison else 0
    improvements = len(comparison["improvements"]) if comparison else 0
    current = 100 * pass_rate(run)
    headline = (
        f"{regressions} regressions detected; pass rate "
        f"{100 * comparison['baseline_pass_rate']:.1f}% → {current:.1f}% "
        f"({comparison['pass_rate_delta_percentage_points']:+.1f} pp)."
        if comparison
        else f"First compatible run: pass rate {current:.1f}% (no baseline)."
    )
    if context.drift.state == "slow_drift":
        headline += (
            f" Slow drift: {context.drift.window}-run mean "
            f"{100 * context.drift.moving_average:.1f}% is below "
            f"{100 * context.drift.threshold:.1f}%."
        )
    errors = sum(r.status != "scored" for r in run.results)
    category_accuracy = 100 * sum(r.category_match for r in run.results) / len(run.results)
    title = f"{context.status.upper()} · LLM evaluation"
    # Dynamic metadata uses plain_text, not Slack markup (no mentions or injected links).
    return {
        "text": f"{title}: {headline} Full report: {context.report_url}",
        "unfurl_links": False,
        "unfurl_media": False,
        "blocks": [
            {"type": "header", "text": {"type": "plain_text", "text": title}},
            {"type": "section", "text": {"type": "plain_text", "text": headline}},
            {
                "type": "section",
                "fields": [
                    {"type": "plain_text", "text": f"Prompt: {run.prompt_version}"[:2000]},
                    {"type": "plain_text", "text": f"Model: {run.model}"[:2000]},
                    {
                        "type": "plain_text",
                        "text": f"Category accuracy: {category_accuracy:.1f}%",
                    },
                    {
                        "type": "plain_text",
                        "text": (
                            f"Cases: {len(run.results)} · Improvements: {improvements} "
                            f"· Errors: {errors}"
                        ),
                    },
                ],
            },
            {
                "type": "context",
                "elements": [
                    {
                        "type": "plain_text",
                        "text": f"Run {run.id} · {run.finished_at.isoformat()}"[:2000],
                    }
                ],
            },
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "Open full HTML diff report"},
                        "url": context.report_url,
                    }
                ],
            },
        ],
    }


def send_slack(
    webhook: SecretStr,
    payload: dict[str, Any],
    *,
    transport: httpx.BaseTransport | None = None,
) -> None:
    # --insecure for university inference must never disable Slack certificate validation.
    try:
        with httpx.Client(
            timeout=10, verify=True, follow_redirects=False, transport=transport
        ) as client:
            response = client.post(webhook.get_secret_value(), json=payload)
    except httpx.TimeoutException as exc:
        raise AlertError(
            "Slack delivery timed out; delivery is uncertain. Check the channel before retrying."
        ) from exc
    except httpx.RequestError as exc:
        raise AlertError(
            "Cannot connect to Slack; check the network and webhook configuration."
        ) from exc
    if response.status_code != 200 or response.text.strip() != "ok":
        raise AlertError(
            f"Slack rejected the notification (HTTP {response.status_code}); "
            "check webhook/channel access."
        )
