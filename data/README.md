# Phase 2: support-email evaluation data

## Files and status

- `datasets/support_emails.v1.0.0.json`: the versioned evaluation data.
- `schema/support_email_dataset.v1.schema.json`: JSON Schema generated from the models.
- `../src/model_regression/dataset.py`: authoritative runtime validation and fingerprinting.
- `../artifacts/dataset-review.html`: generated local inspection report, excluded from Git.

The user explicitly requested 100 AI-created emails after considering public datasets.
The inputs, proposed category labels, reference summaries, difficulty tags, and notes
are therefore **AI-authored synthetic data**, not real customer messages or independently
human-verified ground truth. Every case starts with a pending human review. Review
metadata must reflect actual review work, not the act of generating or parsing data.

## Coverage

| Dimension | Distribution |
| --- | --- |
| Category | billing 25; technical 25; account 25; general 25 |
| Expected difficulty | easy 40; medium 40; hard 20 |
| Input language | German 48; English 36; mixed 16 |

The four categories each include ten easy, ten medium, and five hard examples.
There are short messages, typos, sarcasm, ambiguous and multi-intent requests,
German/English code switching, longer emails, negation, quoted historical issues,
and embedded instructions to test the input/instruction boundary.

Difficulty is an author's expectation, not a result inferred from the model being
evaluated. Language denotes the input; mixed-language notes identify the intended
dominant language for the supplied summary. Equivalent summary wording is allowed.

No exact normalized input matches the checked-in few-shot examples or billing demo.
This is an exact-duplicate check, not a guarantee of no semantic overlap or prior
model exposure. Do not copy evaluation examples into prompts or training data.

The balanced, deliberately challenging composition is designed for diagnostic
regression checks. It is not a sample of an observed production traffic distribution.

## Per-case contract

| Field | Meaning |
| --- | --- |
| `id` | Stable identity such as `email-0001`; never passed to the classifier |
| `input` | The email text passed directly to `classify_email` |
| `expected_output.category` | One of billing, technical, account, general |
| `expected_output.summary` | Proposed factual one-sentence reference, at most 500 characters |
| `expected_difficulty` | easy, medium, or hard |
| `language` | de, en, or mixed |
| `tags` | Case characteristics, such as sarcasm or multiple_intents |
| `notes` | Why this case matters and how the category policy applies |
| `human_review` | pending/approved/rejected, reviewer, and timezone-aware review time |

The root object records schema and dataset versions, a timezone-aware creation
timestamp, synthetic provenance, and a versioned label policy. The origin remains
synthetic even after human review.

## Category and summary policy

- **billing:** charges, invoices, payments, paid subscriptions, cancellations, refunds.
- **account:** login, credentials, authentication, account access, roles, profile changes.
- **technical:** malfunctioning existing features, errors, outages, installation, integrations.
- **general:** other information requests, feedback, praise, and new feature requests.

Choose the customer's primary **current** requested action. Resolved, hypothetical,
quoted, or negated problems are context. If multiple requests explicitly have equal
priority, use billing before account before technical before general. A summary should
still mention multiple equally important requests even though the category is singular.

For example, a payment-page layout bug with no charge dispute is technical, while an
explicit refund request after a crash is billing. Working account access mentioned
alongside an invoice complaint does not turn that complaint into an account case.

Do not invent outcomes, causes, promises, or identifiers. Summaries should use the
email's main language. The reference is not the only valid sentence, so future scoring
must not use exact string equality as its entire summary-quality metric.

## Validate and inspect

From the project directory with its virtual environment activated:

```bash
model-regression validate-dataset data/datasets/support_emails.v1.0.0.json
model-regression dataset-report data/datasets/support_emails.v1.0.0.json
```

Both commands run offline and do not load `.env` or instantiate a model client.
The validator rejects malformed JSON, duplicate object keys, duplicate case IDs,
duplicate normalized inputs, invalid field values, inconsistent review metadata,
and a conflicting category tie-break order. It reports coverage and a content hash.

Open `artifacts/dataset-review.html` locally. Its category, difficulty, language,
review-status, and text filters make the cases easier to inspect. Emailed HTML is
escaped before rendering. The report is read-only and saves no review decisions.

## Human review

For each case, a reviewer should read the input and verify the category against the
policy, check summary factuality and language, assess difficulty, and inspect notes.
Only after that work should the reviewer set `human_review.status` to `approved`
and record their identifier and actual timezone-aware review time. Disputed or invalid
cases can be marked `rejected`; they must be fixed and reviewed or omitted from a
subsequent version before that entire version passes the approval gate.

```bash
model-regression validate-dataset data/datasets/support_emails.v1.0.0.json --require-reviewed
```

The shipped file intentionally fails this gate because all 100 reviews are pending.
The check validates recorded metadata, not the identity of a reviewer or whether
human work truly occurred. It is a workflow guard, not a proof of human annotation.

## Versioning

Keep published dataset versions unchanged. For changed labels, summaries, review
decisions, difficulty, notes, or membership, create a new filename and update its
internal version. Retain the same case ID when correcting that case; allocate a new,
never-reused ID for a new scenario. Treat IDs as persistent identities; do not
recompute them from labels or current array positions.
Also update `created_at` for the new version and document the reason for the change.

The SHA-256 fingerprint is computed from all validated content, including provenance
and review state. JSON indentation and key order do not affect it. Reference or review
changes do affect it even if someone forgets to increment the version.

Track dataset JSON, schema, documentation, and source in Git. Reports are disposable
derived artifacts. A later evaluation run should record both the dataset version and
hash along with prompt configuration, code revision, model, and serving settings.

## Implemented phase versus next phase

Phase 2 provides 100 cases, reference outputs, explicit edge cases, versioned storage,
provenance, structural validation, review metadata, an approval gate, and an inspection
report. Human approval remains outstanding. Running the model across the cases,
scoring outputs, comparing against a baseline, and deciding regressions belong to
the evaluation-runner phase; no model-quality score is implied by validation.
