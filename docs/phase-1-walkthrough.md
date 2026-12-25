# Phase 1 implementation walkthrough

## The feature that will be tested

The regression system needs a small, well-defined feature as its test subject.
Here that feature maps a customer email to a category and a summary:

```text
email text + selected PromptConfig
                |
                v
        validate input text
                |
                v
     build system/user messages
     and optional example pairs
                |
                v
     configured university model
                |
                v
     validate completion envelope
                |
                v
      validate classification JSON
                |
                v
    ClassificationResult or an error
```

`classify_email` in `src/model_regression/classifier.py` is the public function.
Its prompt and client are explicit arguments. That makes it possible to run the
same examples against different prompt versions and configured models later.

## Why the components are separate

| File | Responsibility |
| --- | --- |
| `models.py` | Input/output contracts, examples, generation settings, prompt dataclass |
| `prompts.py` | Safe YAML loading, validation, duplicate-key rejection, config hashing |
| `settings.py` | Endpoint, virtual key, model selection, timeouts |
| `client.py` | HTTP connection lifecycle, request construction, provider-envelope checks |
| `classifier.py` | Message assembly and classification output validation |
| `cli.py` | Local environment loading, files/stdin, commands, JSON output and exit codes |
| `errors.py` | Public application error types |

Changing a provider endpoint does not require changing the classifier. Changing
instructions or examples requires selecting a new YAML prompt. Changing how the
future pipeline scores summaries should not require changing this feature contract.

## What “typed with Pydantic” means

Python type hints help editors and static tools, but a model server can still send
arbitrary data at runtime. Pydantic validates what actually arrived.

`EmailInput` rejects blank, oversized, and non-string email bodies.
`ClassificationResult` rejects unknown categories, extra fields, missing fields,
non-string summaries, and invalid summary lengths.

`PromptConfig` is a Pydantic dataclass rather than a plain dictionary. Loading its
YAML validates the version, timestamp, instructions, generation parameters, and
each nested example before sending a request. Configurations are frozen to prevent
accidental mutation between examples in a future evaluation run.

Strict output validation does not prove that the classification is correct. A
model could return syntactically valid JSON that selects the wrong category or
invents a summary. Evaluating that distinction is the core of the next phase.

## How few-shot examples work

For a prompt with examples, messages are constructed in this order:

1. A system message containing the selected task instructions.
2. A user message containing an example email, encoded as a JSON data field.
3. An assistant message containing its expected classification JSON.
4. Further user/assistant example pairs.
5. A final user message containing the actual email to classify.

Examples teach the desired behavior through context. They are part of the prompt
under test and must be kept separate from held-out golden test cases.

## Why failures are preserved

Suppose a new model returns Markdown around otherwise plausible JSON. Automatically
stripping it would hide a format regression from the evaluator. Likewise, mapping
an unknown category to `general` would turn a failure into an apparently valid answer.

This implementation raises errors instead. Provider problems use `ProviderError`;
invalid feature outputs use `InvalidModelOutputError`. A later runner should count
and report these cases explicitly rather than score only successful examples.

There are no silent model switches, format fallbacks, or automatic retries. If a
future deployment adds those policies, they become part of the feature behavior
and should be versioned, measured, and tested.

## How this becomes a regression detector

In subsequent phases, an evaluation runner can:

1. Load a held-out golden dataset and its revision.
2. Select a baseline prompt/model and a candidate prompt/model.
3. Run this same function on each email and record errors as well as successes.
4. Measure category accuracy, per-class results, format failures, summary quality,
   latency, and provider token usage where available.
5. Compare the candidate with the stored baseline using explicit thresholds and
   suitable uncertainty estimates or repeated runs.
6. Store run metadata and results in SQLite/JSON.
7. Fail the CI quality gate on a measured regression and optionally notify Slack.

Thresholds, scores, regression decisions, and notifications are not yet implemented.
The current client also does not persist token usage or resolved model metadata;
collecting those belongs to the evaluation-run instrumentation.

## Verification levels

- **Offline contract tests:** deterministic tests of our code and invalid responses.
- **Live smoke checks:** a few synthetic emails sent to the configured service to
  check authentication, connectivity, wire compatibility, and basic behavior.
- **Golden-data evaluation:** held-out quality measurements used to compare versions.

Passing one level does not replace the others. In particular, smoke checks do not
establish that a prompt change improves quality, and a checked model alias does not
pin the provider's underlying weights or quantization.
