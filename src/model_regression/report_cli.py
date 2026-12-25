"""Reporting and explicitly enabled Slack delivery, usable without inference credentials."""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import SecretStr

from model_regression.diff_report import write_diff_report
from model_regression.errors import AlertError, EvaluationError
from model_regression.eval_models import EvalRun
from model_regression.report_models import ReportConfig
from model_regression.reporting import load_report_config, prepare_report, report_url
from model_regression.run_store import RunStore
from model_regression.slack_alerts import (
    build_slack_payload,
    send_slack,
    target_fingerprint,
    validate_webhook,
)


@dataclass(frozen=True)
class ReportOptions:
    config: ReportConfig
    directory: Path
    base_url: str | None
    slack: bool = False
    dry_run: bool = False
    webhook: SecretStr | None = field(default=None, repr=False)


def add_reporting_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--report-config",
        type=Path,
        help="Reporting config; defaults to REPORT_CONFIG_PATH or config/reporting.v1.json",
    )
    parser.add_argument(
        "--report-dir", type=Path, help="HTML directory (default: artifacts/reports)"
    )
    parser.add_argument(
        "--report-base-url", help="Hosted report directory URL; overrides REPORT_BASE_URL"
    )
    slack = parser.add_mutually_exclusive_group()
    slack.add_argument("--slack", action="store_true", help="Send a report notification to Slack")
    slack.add_argument(
        "--slack-dry-run", action="store_true", help="Preview Slack JSON without sending"
    )


def add_report_command(commands: argparse._SubParsersAction) -> None:
    report = commands.add_parser("report", help="Generate an HTML diff report from a stored run")
    report.add_argument("run_id")
    report.add_argument("--database", type=Path, default=Path("artifacts/evaluations.sqlite"))
    report.add_argument("--baseline", help="Override the stored baseline with a compatible UUID")
    add_reporting_options(report)


def load_report_options(args: argparse.Namespace) -> ReportOptions:
    config = load_report_config(args.report_config)
    base = (
        args.report_base_url
        if args.report_base_url is not None
        else os.environ.get("REPORT_BASE_URL")
    )
    base = base.strip() if base else None
    report_url(base, "validation")
    if (args.slack or args.slack_dry_run) and not base:
        raise AlertError("Set REPORT_BASE_URL or --report-base-url to the hosted report directory.")
    webhook = validate_webhook(os.environ.get("SLACK_WEBHOOK_URL")) if args.slack else None
    directory = args.report_dir
    if directory is None:
        directory = (
            args.output_dir.parent / "reports"
            if hasattr(args, "output_dir")
            else Path("artifacts/reports")
        )
    return ReportOptions(config, directory, base, args.slack, args.slack_dry_run, webhook)


def emit_report(
    run: EvalRun,
    store: RunStore,
    options: ReportOptions,
    *,
    baseline_id: str | None = None,
) -> dict:
    context = prepare_report(
        run, store, options.config, baseline_id=baseline_id, base_url=options.base_url
    )
    output = write_diff_report(context, options.directory)
    result = {
        "html_report": str(output),
        "report_url": context.report_url,
        "report_status": context.status,
        "drift": context.drift.model_dump(mode="json"),
        "notification_status": "disabled",
    }
    if options.slack or options.dry_run:
        payload = build_slack_payload(context)
        if options.dry_run:
            result.update(notification_status="dry_run", slack_payload=payload)
        else:
            assert options.webhook is not None
            target = target_fingerprint(options.webhook)
            try:
                if store.slack_was_sent(run.id, target):
                    result["notification_status"] = "already_sent"
                else:
                    send_slack(options.webhook, payload)
                    store.record_slack_delivery(run.id, target, context.report_url)
                    result["notification_status"] = "sent"
            except (AlertError, EvaluationError) as exc:
                result.update(notification_status="error", notification_error=str(exc))
                print(f"Alert error: {exc}", file=sys.stderr)
    return result


def run_report(args: argparse.Namespace) -> int:
    options = load_report_options(args)
    store = RunStore(args.database)
    run = store.get(args.run_id)
    result = emit_report(run, store, options, baseline_id=args.baseline)
    print(json.dumps({"run_id": run.id, **result}, indent=2, ensure_ascii=False))
    return 1 if result["notification_status"] == "error" else 0
