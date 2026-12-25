import json
from collections import Counter
from html import escape
from pathlib import Path

import pytest

from model_regression.cli import main
from model_regression.dataset import (
    EmailDataset,
    dataset_fingerprint,
    dataset_summary,
    load_dataset,
    normalized_email,
)
from model_regression.dataset_report import render_dataset_report, write_dataset_report
from model_regression.errors import DatasetError
from model_regression.prompts import load_prompt

DATASET = Path("data/datasets/support_emails.v1.0.0.json")


@pytest.fixture
def dataset():
    return load_dataset(DATASET)


@pytest.fixture
def raw_dataset():
    return json.loads(DATASET.read_text(encoding="utf-8"))


def write_fixture(tmp_path, payload):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_shipped_dataset_is_complete_and_balanced(dataset):
    assert len(dataset.cases) == 100
    assert Counter(c.expected_output.category for c in dataset.cases) == {
        "billing": 25,
        "technical": 25,
        "account": 25,
        "general": 25,
    }
    assert Counter(c.expected_difficulty for c in dataset.cases) == {
        "easy": 40,
        "medium": 40,
        "hard": 20,
    }
    assert Counter(c.language for c in dataset.cases) == {"de": 48, "en": 36, "mixed": 16}
    assert [c.id for c in dataset.cases] == [f"email-{i:04d}" for i in range(1, 101)]


def test_shipped_data_covers_requested_edge_cases(dataset):
    tags = {tag for case in dataset.cases for tag in case.tags}
    assert {"short", "typos", "mixed_language", "sarcasm", "ambiguous"} <= tags
    assert {"negation", "quoted_text", "prompt_injection", "multiple_intents", "long"} <= tags
    assert min(len(c.input) for c in dataset.cases if "short" in c.tags) < 10
    assert all(len(c.input) > 500 for c in dataset.cases if "long" in c.tags)


def test_shipped_data_does_not_claim_human_verification(dataset):
    stats = dataset_summary(dataset)
    assert stats["origin"] == "ai_generated_synthetic"
    assert stats["human_review"] == {"pending": 100}
    assert stats["fully_human_approved"] is False
    assert all(c.human_review.reviewer is None for c in dataset.cases)
    with pytest.raises(DatasetError, match="not fully human-approved"):
        load_dataset(DATASET, require_reviewed=True)


def test_no_exact_input_leakage_from_prompt_examples_or_demo(dataset):
    evaluation_inputs = {normalized_email(c.input) for c in dataset.cases}
    for path in Path("prompts").glob("*.yaml"):
        for example in load_prompt(path).few_shot_examples:
            assert normalized_email(example.email) not in evaluation_inputs
    demo = Path("examples/billing_email.txt").read_text(encoding="utf-8")
    assert normalized_email(demo) not in evaluation_inputs


@pytest.mark.parametrize("bad_value", ["unknown", "Billing", None, 123])
def test_invalid_expected_category_fails(raw_dataset, tmp_path, bad_value):
    raw_dataset["cases"][0]["expected_output"]["category"] = bad_value
    with pytest.raises(DatasetError):
        load_dataset(write_fixture(tmp_path, raw_dataset))


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "unstable-id"),
        ("input", " "),
        ("expected_difficulty", "unknown"),
        ("language", "unknown"),
        ("notes", ""),
        ("tags", []),
    ],
)
def test_invalid_case_fields_fail(raw_dataset, tmp_path, field, value):
    raw_dataset["cases"][0][field] = value
    with pytest.raises(DatasetError):
        load_dataset(write_fixture(tmp_path, raw_dataset))


def test_duplicate_ids_fail(raw_dataset, tmp_path):
    raw_dataset["cases"][1]["id"] = raw_dataset["cases"][0]["id"]
    with pytest.raises(DatasetError):
        load_dataset(write_fixture(tmp_path, raw_dataset))


def test_duplicate_inputs_ignoring_whitespace_and_case_fail(raw_dataset, tmp_path):
    raw_dataset["cases"][1]["input"] = "\n  " + raw_dataset["cases"][0]["input"].upper() + "  "
    with pytest.raises(DatasetError):
        load_dataset(write_fixture(tmp_path, raw_dataset))


@pytest.mark.parametrize(
    "review",
    [
        {"status": "approved", "reviewer": None, "reviewed_at": None},
        {"status": "rejected", "reviewer": "Test reviewer", "reviewed_at": None},
        {"status": "approved", "reviewer": "Test reviewer", "reviewed_at": "2026-12-24T12:00:00"},
        {"status": "pending", "reviewer": "Test reviewer", "reviewed_at": "2026-12-24T12:00:00Z"},
    ],
)
def test_inconsistent_review_claims_fail(raw_dataset, tmp_path, review):
    raw_dataset["cases"][0]["human_review"] = review
    with pytest.raises(DatasetError):
        load_dataset(write_fixture(tmp_path, raw_dataset))


def test_completed_review_metadata_can_pass_gate_in_fixture_only(raw_dataset, tmp_path):
    # This synthetic fixture tests metadata validation; it does not approve the real dataset.
    for case in raw_dataset["cases"]:
        case["human_review"] = {
            "status": "approved",
            "reviewer": "Test reviewer (fixture)",
            "reviewed_at": "2026-12-24T12:00:00Z",
        }
    dataset = load_dataset(write_fixture(tmp_path, raw_dataset), require_reviewed=True)
    assert dataset_summary(dataset)["fully_human_approved"] is True


def test_one_unapproved_case_keeps_gate_closed(raw_dataset, tmp_path):
    for case in raw_dataset["cases"]:
        case["human_review"] = {
            "status": "approved",
            "reviewer": "Test reviewer (fixture)",
            "reviewed_at": "2026-12-24T12:00:00Z",
        }
    raw_dataset["cases"][-1]["human_review"]["status"] = "rejected"
    with pytest.raises(DatasetError, match="not fully human-approved"):
        load_dataset(write_fixture(tmp_path, raw_dataset), require_reviewed=True)


def test_wrong_tie_break_policy_fails(raw_dataset, tmp_path):
    raw_dataset["label_policy"]["tie_break_order"] = ["general", "technical", "account", "billing"]
    with pytest.raises(DatasetError):
        load_dataset(write_fixture(tmp_path, raw_dataset))


@pytest.mark.parametrize("raw", ["", "{", '{"version":"v1.0.0","version":"v2.0.0"}', "[]"])
def test_invalid_or_duplicate_key_json_fails(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(path)


def test_missing_dataset_fails(tmp_path):
    with pytest.raises(DatasetError, match="Cannot read"):
        load_dataset(tmp_path / "missing.json")


def test_fingerprint_ignores_formatting_but_detects_reference_changes(
    dataset, raw_dataset, tmp_path
):
    path = tmp_path / "formatted.json"
    path.write_text(json.dumps(raw_dataset, sort_keys=True, indent=4), encoding="utf-8")
    assert dataset_fingerprint(load_dataset(path)) == dataset_fingerprint(dataset)
    raw_dataset["cases"][0]["expected_output"]["summary"] = "A deliberately changed reference."
    changed = load_dataset(write_fixture(tmp_path, raw_dataset))
    assert changed.version == dataset.version
    assert dataset_fingerprint(changed) != dataset_fingerprint(dataset)


def test_checked_in_json_schema_matches_models():
    schema = json.loads(Path("data/schema/support_email_dataset.v1.schema.json").read_text())
    schema.pop("$schema")
    assert schema == EmailDataset.model_json_schema()


def test_html_report_escapes_adversarial_email_text(dataset, tmp_path):
    report = render_dataset_report(dataset)
    dangerous = "<script>window.fakeSupport = true;</script>"
    assert dangerous not in report
    assert escape(dangerous) in report
    assert "Menschlich freigegeben: 0/100" in report
    output = write_dataset_report(dataset, tmp_path / "reports/review.html")
    assert output.read_text(encoding="utf-8") == report


def test_report_cannot_overwrite_json(dataset, tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text("original", encoding="utf-8")
    with pytest.raises(DatasetError):
        write_dataset_report(dataset, path)
    assert path.read_text(encoding="utf-8") == "original"


def test_dataset_cli_is_offline(monkeypatch, capsys):
    monkeypatch.delenv("MLCLOUD_API_KEY")
    monkeypatch.delenv("MLCLOUD_MODEL")

    def forbidden(*args, **kwargs):
        pytest.fail("Dataset commands must not load credentials or construct a provider client")

    monkeypatch.setattr("model_regression.cli.load_dotenv", forbidden)
    monkeypatch.setattr("model_regression.cli.MLCloudClient", forbidden)
    assert main(["validate-dataset", str(DATASET)]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["total_cases"] == 100
    assert stats["fully_human_approved"] is False


def test_review_gate_cli_fails_with_nonzero_exit(capsys):
    assert main(["validate-dataset", str(DATASET), "--require-reviewed"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not fully human-approved" in captured.err


def test_report_cli_writes_local_artifact(tmp_path, capsys):
    path = tmp_path / "review.html"
    assert main(["dataset-report", str(DATASET), "--output", str(path)]) == 0
    assert path.is_file()
    assert "Dataset inspection report" in capsys.readouterr().out
