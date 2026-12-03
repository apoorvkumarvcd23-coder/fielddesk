# Frozen development and held-out evaluation - XF04

The [v1 protocol and case files](../fixtures/evaluation-v1/PROTOCOL.md) were
committed at [3331dee](https://github.com/apoorvkumarvcd23-coder/fielddesk/commit/3331deef29607c9752465ff6222ef1fd7b06ff1c)
before case inference or tuning. A fixed manifest SHA256 in the runner rejects
changed corpus, labels or split bytes. Its hash basis normalizes CRLF to Git LF.
Future data versions require a new explicit freeze, not edited old labels.

Development has 24 cases: eight answerable, eight unsupported and eight HTTP
denials. Held-out has sixteen: eight answerable and eight unsupported. Each
unsupported group includes two explicit policy/human handoffs, reported
separately from its six factual unknowns. Four synthetic documents include three
reader-visible manuals and a restricted canary visible only to another actor.

## Run and preserve observations

Install the existing requirements and explicitly provision local
`nomic-embed-text:v1.5` and `qwen3.5:9b` with a compatible Ollama version:

```sh
python evaluate_frozen.py --output artifacts/frozen-development.json
python evaluate_frozen.py --split heldout --confirm-heldout --output artifacts/frozen-heldout.json
```

`--postgres` creates/stops an owned disposable pgvector container. Otherwise each
command owns/removes a temporary SQLite database. Neither command reads `.env`,
the configured application/test database or personal data. The Nomic digest and
768 dimensions are pinned; generation records its installed digest and the
existing runtime adapter checks it around each call. Existing prompt, cutoff 0.35,
temperature 0/seed 7/context 4096/output 400 and application code are unchanged.

The default split is development. Held-out requires explicit confirmation.
CI runs development; the deliberate commit-message marker
`[evaluate-heldout-v1]` opts the initial assessment into held-out execution after
development. Ordinary later pushes do not automatically expose held-out scores.
This first assessment spends v1's procedural holdout: further optimization must
not use its outcomes as development feedback. Use a fresh frozen holdout for a
later unseen release assessment, or label repeat v1 results as repeat diagnostics.

Every case remains in the report, including wrong routing, handoffs, permission
status mismatches and model errors. It records actual answers/citations, retrieved
keys/scores, immutable version IDs, model/digest, trace token counters and timing.
Retrieval timing and answer-endpoint/returned model timings are separate per row;
the overall p50/p95 mixes case types and includes harness work, not a fair runtime
benchmark. Token sums include only returned trace counters; incomplete calls may
have no counters. Operational errors do not count as correct unsupported routing.

The runner independently reopens citations using the same identity and checks
IDs/version/space, permitted quote text and the restricted canary. HTTP denials
cover missing/invalid/disabled identities, ungranted/revoked/global-disabled
sources, foreign traces and requester ingestion. The CI exit checks collection
and privacy/structural failures; it does not turn a missed quality target into a
passed release. A green CI means the assessment ran, not that all answers are good.

## Review and boundaries

The manifest predetermines ten answer IDs for manual semantic review: the eight
development answerable cases and first two held-out answerable cases. Compare
the raw answers and quotes against their frozen expected facts; preserve
refusals/misses instead of substituting easier answers. Citation matching is
structural validation, not semantic support/relevance. The old 16-case offline
baseline and XF03 hash/Nomic diagnostic remain unchanged and separate.

The corpus and questions are synthetic and were authored together. The split is
procedural, not an independent generalisation estimate. With only three permitted
manuals, hit-at-3 is a weak coverage sanity check. The final 7/8 retrieval/handoff,
zero-leak and semantic review targets remain release gates, not inferred from
these small counts. Full F01-F15/v1 acceptance remains open.

Native [4 December evidence](evaluation-native-2026-12-04.json) records actual
Nomic development retrieval and eight HTTP denials. Host Ollama 0.17.7 rejected
the current Qwen tag as requiring a newer runtime, so native generation is
explicitly absent. The existing supported CI Ollama image supplies separate
actual model/pgvector generation reports. No host-wide runtime upgrade or paid
inference service is part of this task. New evaluator tests use labelled unit
adapters; they are not real inference evidence.
