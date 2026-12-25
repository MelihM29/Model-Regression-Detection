"""Fresh base-vs-PR evaluations. PR input consists only of validated prompt files."""

import argparse
import asyncio
import html
import json
import os
from dataclasses import dataclass
from pathlib import Path

from model_regression.async_client import AsyncMLCloudClient
from model_regression.comparison import compare_runs
from model_regression.configuration import load_eval_config, load_reporting_config
from model_regression.dataset import load_dataset
from model_regression.errors import EvaluationError, ModelRegressionError
from model_regression.evaluation import evaluate
from model_regression.models import PromptConfig
from model_regression.prompts import load_prompt, prompt_fingerprint
from model_regression.report_cli import ReportOptions, emit_report
from model_regression.run_store import RunStore
from model_regression.settings import MLCloudSettings


@dataclass(frozen=True)
class PromptPair:
    path: str
    baseline: PromptConfig
    candidate: PromptConfig
    judge: PromptConfig
    note: str = ""


def prompt_files(root: Path) -> dict[str, Path]:
    if root.is_symlink():
        raise EvaluationError("The prompts directory cannot be a symlink.")
    if not root.is_dir():
        raise EvaluationError("The candidate prompts directory is missing.")
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise EvaluationError("Symlinks are not supported inside the prompts directory.")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = path
    return files


def changed_files(base: Path, candidate: Path) -> list[str]:
    old, new = prompt_files(base), prompt_files(candidate)
    return [
        name
        for name in sorted(old.keys() | new.keys())
        if name not in old or name not in new or old[name].read_bytes() != new[name].read_bytes()
    ]


def plan_pairs(
    base: Path,
    candidate: Path,
    *,
    baseline_prompt: Path,
    judge_prompt: Path,
) -> tuple[list[PromptPair], list[str]]:
    if not baseline_prompt.is_relative_to(base) or not judge_prompt.is_relative_to(base):
        raise EvaluationError(
            "Baseline and judge prompts must be inside the trusted prompts directory."
        )
    old, new = prompt_files(base), prompt_files(candidate)
    changes = changed_files(base, candidate)
    active = load_prompt(baseline_prompt)
    fixed_judge = load_prompt(judge_prompt)
    pairs = []
    notes = []
    for name in changes:
        if Path(name).suffix.lower() not in {".yaml", ".yml"}:
            notes.append(f"Non-YAML prompt-directory change: {name}")
            continue
        if name not in new:
            raise EvaluationError("Versioned prompt YAML files must be retained, not deleted.")
        proposed = load_prompt(new[name])
        if Path(name).name.startswith("judge."):
            # Keep the ruler identical for both runs; judge calibration needs human labels.
            if proposed.few_shot_examples:
                raise EvaluationError("Judge prompts cannot contain classification examples.")
            candidate_active = candidate / baseline_prompt.relative_to(base)
            if not candidate_active.is_file():
                raise EvaluationError("The active classifier prompt is missing from the PR.")
            pairs.append(
                PromptPair(
                    name,
                    active,
                    load_prompt(candidate_active),
                    proposed,
                    "Judge revision: both sides use the proposed judge. This checks integration, "
                    "not judge calibration against human ratings.",
                )
            )
        else:
            previous = load_prompt(old[name]) if name in old else active
            pairs.append(
                PromptPair(
                    name,
                    previous,
                    proposed,
                    fixed_judge,
                    "New prompt: compared with the configured active baseline."
                    if name not in old
                    else "Existing prompt: compared with its base-branch version.",
                )
            )
    return pairs, notes


def summary_markdown(summary: dict) -> str:
    # Escape arbitrary paths/model strings so the PR cannot inject markup or mentions.
    def text(value):
        escaped = html.escape(str(value)).replace("\n", " ")
        for char in "|@[]()*_`#!\\":
            escaped = escaped.replace(char, f"&#{ord(char)};")
        return escaped

    lines = [
        "<!-- model-regression-ci -->",
        "## LLM regression evaluation",
        f"**Status: {summary['status'].upper()}**",
        "",
        "| Prompt | Baseline pass rate | PR pass rate | Delta | Regressions | Result |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in summary["evaluations"]:
        comparison = item["comparison"]
        lines.append(
            f"| {text(item['path'])} | {100 * comparison['baseline_pass_rate']:.1f}% | "
            f"{100 * comparison['current_pass_rate']:.1f}% | "
            f"{comparison['pass_rate_delta_percentage_points']:+.1f} pp | "
            f"{len(comparison['regressions'])} | {text(item['status']).upper()} |"
        )
    for message in (*summary["notes"], *summary["errors"]):
        lines.extend(["", text(message)])
    lines.extend(
        [
            "",
            "Download the workflow's **llm-regression-reports** artifact and open "
            "`index.html` for the HTML diffs and raw per-case results.",
            "",
            "Synthetic references are pending human review. WARN is nonblocking; "
            "FAIL/ERROR blocks the required check. No deployment is performed.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_ci_summary(directory: Path, summary: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (directory / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    links = "".join(
        f"<li>{html.escape(item['path'])} — "
        f'<a href="reports/{html.escape(item["run_id"], quote=True)}.html">HTML diff</a></li>'
        for item in summary["evaluations"]
    )
    (directory / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>CI evaluation reports</title>'
        "<h1>LLM regression evaluation</h1><p>Status: "
        + html.escape(summary["status"].upper())
        + "</p><ul>"
        + links
        + "</ul><pre>"
        + html.escape(summary_markdown(summary))
        + "</pre></html>",
        encoding="utf-8",
    )


async def evaluate_pairs(
    pairs: list[PromptPair],
    args: argparse.Namespace,
    settings: MLCloudSettings,
    summary: dict,
) -> int:
    config = load_eval_config(args.config)
    reporting_config = load_reporting_config(args.report_config)
    dataset = load_dataset(args.dataset, require_reviewed=args.require_reviewed)
    store = RunStore(args.output_dir / "evaluations.sqlite")
    options = ReportOptions(reporting_config, args.output_dir / "reports", None)
    baselines = {}
    exit_code = 0
    async with AsyncMLCloudClient(settings) as client:
        for pair in pairs:
            key = (prompt_fingerprint(pair.baseline), prompt_fingerprint(pair.judge))
            if key not in baselines:
                baseline = await evaluate(
                    pair.baseline,
                    dataset,
                    client=client,
                    judge_prompt=pair.judge,
                    config=config,
                    judge_model=args.judge_model,
                )
                store.save(baseline, args.output_dir / "runs")
                emit_report(baseline, store, options)
                if any(r.status != "scored" for r in baseline.results):
                    raise EvaluationError(
                        "The fresh baseline has request/output/judge errors; comparison is blocked."
                    )
                baselines[key] = baseline
            baseline = baselines[key]
            current = await evaluate(
                pair.candidate,
                dataset,
                client=client,
                judge_prompt=pair.judge,
                config=config,
                judge_model=args.judge_model,
            )
            comparison = compare_runs(current, baseline)
            current = current.model_copy(update={"comparison": comparison})
            store.save(current, args.output_dir / "runs")
            reporting = emit_report(current, store, options)
            errors = any(r.status != "scored" for r in current.results)
            status = (
                "error"
                if errors
                else (
                    "fail"
                    if comparison["severity"] == "critical"
                    else "warn"
                    if comparison["severity"] == "warning"
                    else "pass"
                )
            )
            if errors:
                exit_code = 1
            elif status == "fail" and exit_code != 1:
                exit_code = 3
            summary["evaluations"].append(
                {
                    "path": pair.path,
                    "run_id": current.id,
                    "baseline_run_id": baseline.id,
                    "status": status,
                    "comparison": comparison,
                    "metrics": current.metrics,
                    "html_report": reporting["html_report"],
                    "note": pair.note,
                }
            )
            if pair.note:
                summary["notes"].append(f"{pair.path}: {pair.note}")
            # Save partial evidence if a later candidate/provider fails.
            write_ci_summary(args.output_dir, summary)
    return exit_code


def add_ci_command(commands: argparse._SubParsersAction) -> None:
    ci = commands.add_parser("ci", help="Evaluate base and changed PR prompts in fresh paired runs")
    ci.add_argument("--candidate-prompts", type=Path, required=True)
    ci.add_argument("--baseline-prompt", type=Path, default=Path("prompts/v1.0.0.yaml"))
    ci.add_argument("--judge-prompt", type=Path, default=Path("prompts/judge.v1.0.0.yaml"))
    ci.add_argument("--judge-model")
    ci.add_argument(
        "--dataset", type=Path, default=Path("data/datasets/support_emails.v1.0.0.json")
    )
    ci.add_argument("--config", type=Path)
    ci.add_argument("--report-config", type=Path)
    ci.add_argument("--require-reviewed", action="store_true")
    ci.add_argument("--output-dir", type=Path, default=Path("artifacts/ci"))


def run_ci(args: argparse.Namespace, settings: MLCloudSettings) -> int:
    summary = {
        "schema_version": "1.0",
        "status": "error",
        "exit_code": 1,
        "evaluations": [],
        "notes": [],
        "errors": [],
        "source": {
            "base_sha": os.environ.get("CI_BASE_SHA"),
            "head_sha": os.environ.get("CI_HEAD_SHA"),
        },
    }
    try:
        if args.candidate_prompts.is_symlink():
            raise EvaluationError("The candidate prompts directory cannot be a symlink.")
        base = Path("prompts").resolve()
        pairs, notes = plan_pairs(
            base,
            args.candidate_prompts.resolve(),
            baseline_prompt=args.baseline_prompt.resolve(),
            judge_prompt=args.judge_prompt.resolve(),
        )
        summary["notes"].extend(notes)
        if not pairs:
            summary["notes"].append("No classifier/judge YAML changes; inference was not needed.")
            code = 0
        else:
            code = asyncio.run(evaluate_pairs(pairs, args, settings, summary))
        summary["exit_code"] = code
        summary["status"] = (
            "error"
            if code == 1
            else "fail"
            if code == 3
            else "warn"
            if any(r["status"] == "warn" for r in summary["evaluations"])
            else "pass"
        )
    except ModelRegressionError as exc:
        summary["errors"].append(str(exc))
    except (OSError, UnicodeError):
        summary["errors"].append("Cannot read CI inputs or write evaluation artifacts.")
    write_ci_summary(args.output_dir, summary)
    print(json.dumps(summary, indent=2))
    return summary["exit_code"]
