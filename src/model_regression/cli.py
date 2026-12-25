"""Command-line entry points for classification, datasets, and regression evaluations."""

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from model_regression.ci_runner import add_ci_command, run_ci
from model_regression.classifier import classify_email
from model_regression.client import MLCloudClient
from model_regression.dataset import dataset_summary, load_dataset
from model_regression.dataset_report import write_dataset_report
from model_regression.errors import ModelRegressionError
from model_regression.eval_cli import add_evaluation_commands, offline_command, run_evaluation
from model_regression.prompts import load_prompt, prompt_fingerprint
from model_regression.report_cli import run_report
from model_regression.settings import MLCloudSettings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Versioned support-email classification and regression evaluation"
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Disable TLS certificate verification for this run (temporary development use)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="List model IDs visible to your ML Cloud virtual key")
    validate = commands.add_parser(
        "validate-prompt", help="Validate a YAML prompt without API access"
    )
    validate.add_argument("path", type=Path)
    dataset = commands.add_parser("validate-dataset", help="Validate evaluation data offline")
    dataset.add_argument("path", type=Path)
    dataset.add_argument("--require-reviewed", action="store_true", help="Require human approval")
    report = commands.add_parser(
        "dataset-report", help="Create a standalone HTML inspection report"
    )
    report.add_argument("path", type=Path)
    report.add_argument("--output", type=Path, default=Path("artifacts/dataset-review.html"))
    classify = commands.add_parser(
        "classify", help="Classify an email through the university service"
    )
    classify.add_argument("--prompt", type=Path, default=Path("prompts/v1.0.0.yaml"))
    email = classify.add_mutually_exclusive_group(required=True)
    email.add_argument("--email", help="Email body as text")
    email.add_argument("--email-file", type=Path, help="UTF-8 email file; use - for standard input")
    add_evaluation_commands(commands)
    add_ci_command(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "report":
            load_dotenv(args.env_file, override=False)
            return run_report(args)
        if args.command in {"history", "compare"}:
            return offline_command(args)
        if args.command == "validate-dataset":
            dataset = load_dataset(args.path, require_reviewed=args.require_reviewed)
            print(json.dumps(dataset_summary(dataset), indent=2, ensure_ascii=False))
            return 0
        if args.command == "dataset-report":
            dataset = load_dataset(args.path)
            output = write_dataset_report(dataset, args.output)
            print(f"Dataset inspection report: {output}")
            return 0
        if args.command == "validate-prompt":
            prompt = load_prompt(args.path)
            print(
                json.dumps(
                    {
                        "version": prompt.version,
                        "timestamp": prompt.timestamp.isoformat(),
                        "sha256": prompt_fingerprint(prompt),
                        "few_shot_examples": len(prompt.few_shot_examples),
                        "generation": prompt.generation.model_dump(),
                    },
                    indent=2,
                )
            )
            return 0
        # Read only this explicit file; do not search parent directories for credentials.
        # Already exported environment variables take precedence.
        load_dotenv(args.env_file, override=False)
        settings = MLCloudSettings.from_env(require_model=args.command != "models")
        if args.insecure:
            settings = settings.model_copy(update={"verify_tls": False})
            print(
                "Warning: TLS certificate verification is disabled for this run; "
                "the server's identity is not verified.",
                file=sys.stderr,
            )
        if args.command == "models":
            with MLCloudClient(settings) as client:
                print(json.dumps(client.list_models(), indent=2))
            return 0
        if args.command == "ci":
            return run_ci(args, settings)
        if args.command == "evaluate":
            return run_evaluation(args, settings)
        prompt = load_prompt(args.prompt)
        if args.email is not None:
            email_text = args.email
        elif args.email_file == Path("-"):
            email_text = sys.stdin.read()
        else:
            email_text = args.email_file.read_text(encoding="utf-8")
        with MLCloudClient(settings) as client:
            result = classify_email(email_text, prompt, client=client)
        print(result.model_dump_json(indent=2))
        return 0
    except ModelRegressionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except ValidationError:
        print("Error: invalid input; the email must contain 1–50,000 characters.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Evaluation interrupted; no completed run was saved.", file=sys.stderr)
        return 130
    except (OSError, UnicodeError):
        print(
            "Error: cannot read the email or environment file; check its path and encoding.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
