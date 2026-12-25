"""Run from the project directory after installation and configuring .env."""

from pathlib import Path

from dotenv import load_dotenv

from model_regression import MLCloudClient, MLCloudSettings, classify_email, load_prompt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)

prompt = load_prompt(PROJECT_ROOT / "prompts/v1.0.0.yaml")
email = (PROJECT_ROOT / "examples/billing_email.txt").read_text(encoding="utf-8")

with MLCloudClient(MLCloudSettings.from_env()) as client:
    result = classify_email(email, prompt, client=client)

print(result.model_dump_json(indent=2))
