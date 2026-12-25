# Prompt maintenance

Classifier prompts are versioned YAML files (`v1.0.0.yaml`, `v1.1.0.yaml`).
Summary scoring uses a separate judge prompt (`judge.v1.0.0.yaml`). Each file
contains its version, timestamp, system instructions, examples, and generation
settings. Validate a change with `model-regression validate-prompt <path>`.

`v2.0.0.yaml` is an intentionally degraded demo that always predicts `general`.
Adding it in a PR exercises the live regression gate against `v1.0.0.yaml`.
It is not the active baseline or a production candidate; close its demonstration
PR after inspecting the failed check and reports.

For a new classifier version, copy the current prompt into a new versioned file
and update its metadata. CI compares new versions with the configured active
baseline, currently `v1.0.0.yaml`; editing an existing classifier compares it
with the same file on the target branch. Keep published versions available.

Changes to the judge use the proposed judge for both classifier evaluations.
That checks integration and keeps scoring consistent within the comparison;
it does not establish that the revised judge is calibrated.

Every pull request runs offline tests and Docker builds. Prompt directory
changes also produce a CI summary, HTML index, and PR comment. Documentation-only
changes in this directory exercise reporting without model inference; they do
not provide evidence about model quality. YAML changes run fresh baseline and
candidate evaluations. See the repository README for thresholds and credentials.
