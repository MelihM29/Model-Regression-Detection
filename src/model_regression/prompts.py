"""Load complete prompt versions safely and fingerprint their validated content."""

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import TypeAdapter, ValidationError

from model_regression.errors import PromptConfigError
from model_regression.models import PromptConfig

PROMPT_ADAPTER = TypeAdapter(PromptConfig)


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """A duplicate key must not silently change a versioned prompt."""


def _unique_mapping(loader: _UniqueKeySafeLoader, node: yaml.MappingNode) -> dict[str, Any]:
    loader.flatten_mapping(node)
    result: dict[str, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if not isinstance(key, str) or key in result:
            raise yaml.constructor.ConstructorError(
                None, None, "mapping keys must be unique strings", key_node.start_mark
            )
        result[key] = loader.construct_object(value_node, deep=True)
    return result


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping
)


def load_prompt(path: str | Path) -> PromptConfig:
    """Load YAML without executing constructors; reject invalid or ambiguous config."""
    try:
        data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_UniqueKeySafeLoader)
    except (OSError, UnicodeError) as exc:
        raise PromptConfigError(
            "Cannot read the prompt file; check its path and UTF-8 encoding."
        ) from exc
    except yaml.YAMLError as exc:
        raise PromptConfigError(
            "Invalid prompt YAML; use safe YAML with unique string keys."
        ) from exc
    try:
        return PROMPT_ADAPTER.validate_python(data)
    except ValidationError as exc:
        # Field locations are useful; raw values may contain customer data.
        fields = ", ".join(".".join(map(str, error["loc"])) for error in exc.errors())
        raise PromptConfigError(
            f"Invalid prompt configuration. Check fields: {fields or 'root'}."
        ) from exc


def prompt_fingerprint(prompt: PromptConfig) -> str:
    """Hash the normalized config, independent of YAML comments and key ordering."""
    canonical = json.dumps(
        PROMPT_ADAPTER.dump_python(prompt, mode="json"),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
