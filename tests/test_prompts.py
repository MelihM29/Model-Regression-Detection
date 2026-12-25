from dataclasses import replace

import pytest

from model_regression import load_prompt, prompt_fingerprint
from model_regression.errors import PromptConfigError


@pytest.mark.parametrize("version,count", [("v1.0.0", 0), ("v1.1.0", 4)])
def test_bundled_prompt_versions(version, count):
    prompt = load_prompt(f"prompts/{version}.yaml")
    assert prompt.version == version
    assert prompt.timestamp.tzinfo is not None
    assert len(prompt.few_shot_examples) == count


@pytest.mark.parametrize(
    "yaml_text",
    [
        "",
        "- a list is not a prompt",
        "version: v1.0.0\nversion: v2.0.0\n",
        "system_prompt: [unterminated",
        "!!python/object/apply:os.system ['echo unsafe']",
        "version: wrong\ntimestamp: '2026-12-24T12:00:00Z'\nsystem_prompt: Test",
        "version: v1.0.0\ntimestamp: '2026-12-24T12:00:00'\nsystem_prompt: Test",
        "version: v1.0.0\ntimestamp: '2026-12-24T12:00:00Z'\nsystem_prompt: ' '",
        "version: v1.0.0\ntimestamp: '2026-12-24T12:00:00Z'\nsystem_prompt: Test\nunknown: true",
        "version: v1.0.0\ntimestamp: '2026-12-24T12:00:00Z'\nsystem_prompt: Test\n"
        "generation: {response_format: auto}",
    ],
)
def test_bad_prompt_configs_fail_early(tmp_path, yaml_text):
    path = tmp_path / "prompt.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(PromptConfigError):
        load_prompt(path)


def test_missing_prompt_file_is_reported(tmp_path):
    with pytest.raises(PromptConfigError, match="Cannot read"):
        load_prompt(tmp_path / "missing.yaml")


def test_fingerprint_ignores_yaml_formatting(tmp_path):
    first = tmp_path / "one.yaml"
    second = tmp_path / "two.yaml"
    first.write_text(
        "version: v1.0.0\ntimestamp: '2026-12-24T12:00:00Z'\nsystem_prompt: Test\n",
        encoding="utf-8",
    )
    second.write_text(
        "# Same config, different layout\nsystem_prompt: Test\n"
        "timestamp: '2026-12-24T12:00:00Z'\nversion: v1.0.0\n",
        encoding="utf-8",
    )
    assert prompt_fingerprint(load_prompt(first)) == prompt_fingerprint(load_prompt(second))


def test_fingerprint_detects_changes_even_when_version_was_not_bumped(prompt):
    changed = replace(prompt, system_prompt=prompt.system_prompt + "\nNew instruction.")
    assert prompt_fingerprint(changed) != prompt_fingerprint(prompt)
