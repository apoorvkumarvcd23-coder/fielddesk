# FieldDesk — December 2026 implementation plan

## Immediate core milestone — 17 November 2026

The core is needed for resume demonstrations within the next ten days. On 8,
11 and 14 November build migrations/chunks/jobs, actual local embedding/LLM
retrieval in PostgreSQL/pgvector, permission filtering, source-validated answers,
review queue/interface and the existing approved-ticket workflow. Include real
model evidence, restart/idempotency checks and eight permission-denial cases.
Record the 16-case diagnostic honestly. The larger held-out evaluation and full
v1 quality/hardening gates follow after the core, through December. Final core
acceptance is 17 November; mocked inference alone does not satisfy it.

## Current extension — XF01

Current main fixes per-space target advancement when indexing already-known
source versions and expands exact-span, duplicate-content/grant and actual
publication-rollback regressions. See [corpus replacement contracts](INDEXING_RUNBOOK.md#corpus-replacement-and-replay--xf01).
The existing v0.1.0 core was accepted 18 November; its tag remains unchanged.
Migrations are unchanged, and this increment does not complete the later
held-out quality, retention or full v1 release gates.

## Source-grounded starting point

### XF04 frozen labelled evaluation - 4 December

F09's corpus and 24 development/16 held-out cases were committed before inference
or tuning. Development includes 8 answerable/8 unsupported/8 denial; held-out has
8 answerable/8 unsupported. The runner pins hashes/models, preserves every
response/error/miss, separates factual/policy handoffs, independently checks
permitted citations and records actual tokens/timing. Held-out runs require an
explicit opt-in and are not repeated automatically during later tuning. See
[the reproducible protocol and limits](FROZEN_EVALUATION.md). These small synthetic
cases are a procedural split, not generalisation or full release proof. Native
generation is unavailable on the installed runtime and is labelled separately
from the existing actual-model/pgvector CI evidence.

### XF03 model-space compatibility and comparison — 28 November

Explicit Ollama digest/dimension pins, strict space metadata, query-space
snapshot checks and registered-metadata verification extend F05. Twenty
compatibility cases and two diagnostic cases supplement the existing suite.
`compare_retrieval.py` indexes the same three permitted manuals and restricted
synthetic canary in isolated hash/Nomic spaces, preserving the original 16-case
legacy chat diagnostic separately. Rankings and the runtime cutoff are reported
separately, with all misses and exact hashes/space metadata. Native actual local
Nomic and a separate clean pgvector CI run supply evidence; this does not satisfy
F09's held-out evaluation, generation-quality or full v1 release gates. See
[the comparison contract and results](RETRIEVAL_COMPARISON.md).

### XF02 lease renewal and retry boundaries — 24 November

Workers now renew a live token between bounded embedding batches and before
publication. Renewal never shortens the deadline, increments attempts or revives
an expired/replaced token. Losing ownership stops further batch calls; atomic
publication preserves the previous ready corpus until a complete replacement.
`--lease-seconds` accepts 1–3600 seconds, default 300. One individual adapter
call must still finish within the active lease.

Fourteen added cases cover multi-batch progress, exact expiry, stale-token
renew/fail/publish denial, durable backoff/exhaustion, duplicate contention and
duration/CLI validation. Native 85 tests, actual learned worker crash/replay and
unchanged 16-case offline diagnostic pass. See [the runbook](INDEXING_RUNBOOK.md#lease-renewal-and-retries--xf02).
Full current-head SQLite/pgvector/model/browser CI remains the publication gate.
No migration rewrite, explicit failed-job requeue or held-out quality claim.

### Core acceptance — 17 November 2026

The [bounded core audit](CORE_ACCEPTANCE.md) verifies the complete vertical
workflow and its model/permission/restart evidence from clean checkouts. Its
allowed project wording is deliberately narrower than the full December plan.
v0.1.0 tagging requires the reviewed acceptance commit's complete CI to pass.

### Process-restart gate — 16 November 2026

The [actual native and clean Linux/pgvector workflow](OPERATOR_WORKFLOW.md)
now verifies full app-process stop/start, exact durable review/ticket/job state,
post-restart user boundaries and a new cited model answer. Historical CORE08
same-process app-instance evidence stays separately labelled. Final four-project
clean-clone/claim audit remains 17 November, with held-out quality and full v1
hardening gates still scheduled for December.

### Implemented operator slice — 14 November 2026

The root vanilla HTML/JS workspace now connects identity-scoped document ingest,
learned index jobs, source-checked answers, opt-in durable review and explicitly
human-approved tickets. Existing offline UI/API and the 16-case diagnostic remain
separate. See [workflow contracts and run instructions](OPERATOR_WORKFLOW.md) and
the [claim ledger](CLAIM_EVIDENCE.md). Final core acceptance remains 17 November;
the 40-case held-out evaluation and broader hardening are December gates. The
following starting-point review is historical, not current implementation status.

Reviewed main `52824bb4892e5fe690db34d1b0de06e953f96c51`: `app.py`, settings,
management/seed commands, interface, Compose, test/CI definitions and evaluation.
The current app uses shared user/operator keys, deterministic 256-dimensional
hash vectors, exact excerpt answers and optional pgvector storage. Actions are
approval-gated and idempotent. There is no local LLM, versioned chunk corpus,
document-level permission model, separate index worker or review queue yet.

The existing 16-question development diagnostic records 9/10 top-1 retrieval,
4/6 appropriate unsupported/escalation handoffs and 18/18 source-matching quotes.
Quotes matching their source do not establish question answering quality. Keep
this baseline and its three misses for comparison.

## Bounded v1 architecture

Keep Python/FastAPI and the existing interface; split modules by API, persistence,
retrieval, generation, authorisation and jobs rather than rewriting the frontend.
Make PostgreSQL/pgvector the full-feature v1 storage. Retain the SQLite/hash mode
as an explicitly labelled offline demo and deterministic test baseline.

Add versioned migrations and records for identities/roles, documents, immutable
document versions, chunks with source offsets, access grants, embedding spaces,
index jobs, chat/review references and existing approval actions/tickets. The
embedding space stores model identifier/digest, dimensions and chunking version;
never mix existing 256-dimensional hashes with learned vectors.

Use a local Ollama embedding adapter and a small local generation model selected
after a hardware probe. Record exact model identifiers, dimensions and settings
and require an explicit model-download setup step. Set input/output budgets,
timeouts and cancellation. Default tests use deterministic adapters; a separate
real-model acceptance run is mandatory. No paid inference service is required.

The indexing worker claims durable jobs transactionally, uses leases and bounded
retries, and resumes after restart. A job is identified by document-version and
embedding-space, so retries cannot create duplicate chunks. Mark a version ready
only after its full index succeeds; keep the previous ready version queryable
during a replacement. Deleted/revoked versions cannot remain retrievable.

## Permission and answer boundaries

Use generated local identities with user/operator/admin roles. Bind requests to
an identity, not a client-supplied role. Filter access grants in the database
before similarity search and before placing text in the prompt. Recheck current
version/revocation at answer assembly. Test direct source URLs, review queues,
traces and citations for cross-role leaks as well as the search endpoint.

Generation receives only permitted retrieved chunks. Its structured result must
name source/chunk IDs and quote supporting spans. Validate IDs and quotes against
that request's authorised evidence; unsupported output becomes a handoff. Model
output cannot approve tickets, execute document instructions or call arbitrary
tools. Preserve explicit operator approval and transactional ticket creation.

Persist unanswered/low-support queries in a bounded operator review queue with
states `open`, `in_review`, `resolved`. Store only the opted-in/synthetic query
content needed for review, with identity scope, retention/deletion controls and
no authentication secrets. Traces retain identifiers, model/token counters,
durations and outcomes without full prompt logging by default.

## Task sequence and acceptance

| ID | Work unit | Observable acceptance |
| --- | --- | --- |
| F01 | Modular app and migrations | Existing tests/baseline still run; upgrades preserve current demo data |
| F02 | Document versions and chunk/source records | Deterministic boundaries/offsets; duplicate ingest is stable; version replacement is explicit |
| F03 | Durable indexing jobs | API returns job status promptly; restart/retry produces one complete ready version |
| F04 | Identity and document permissions | At least eight cross-role tests deny retrieval, source and queue leaks |
| F05 | Local embedding adapter and space metadata | Real embedding vectors fit declared dimensions; model switch triggers separate reindex |
| F06 | Bounded local generation with citation checks | Unsupported/invalid citations hand off; timeout is visible; no automatic actions |
| F07 | Persistent operator review queue | Queries can be triaged/resolved and survive restart without privilege leaks |
| F08 | Ingest/version/job/review interface | Operator can upload approved text, follow indexing and resolve an unanswered question |
| F09 | Expanded labelled evaluation | Preserve 16-case baseline; add 40 cases split 24 development/16 held-out before tuning and record corpus/version |
| F10 | Actual local-model demonstration | Ingest, answer, deny restricted evidence and handle model outage on the documented hardware |
| F11 | Worker recovery and reindex drills | Kill/restart worker, expire a lease and repeat ingest without duplicate ready chunks |
| F12 | Privacy, quotas and observability | Size/context limits, retention and secret-free diagnostics tested; actual token counters recorded |
| F13 | End-to-end user/operator scenario | Answer -> handoff -> review -> approved ticket workflow passes with PostgreSQL |
| F14 | Clean-clone deployment | App/worker/database start with generated credentials; local model setup is explicit and health-checked |
| F15 | Release evaluation and runbook | Security/evaluation gates pass; model/dataset/hardware and known misses documented |

## Evaluation and release gates

Use at least eight held-out answerable and eight held-out unsupported questions
within F09's 16 held-out cases, plus the eight permission-denial cases. Target at
least 7/8 hit-at-3 for answerable and 7/8 correct handoffs for unsupported cases,
100% validated citation IDs/quotes, and zero permission leaks. These are release
targets, not current results. Also manually assess support/relevance of ten
generated answers; lexical quote checks alone cannot prove grounding.

Record retrieval and generation separately, confidence/handoff decisions,
model/digest, corpus/chunk versions, p50/p95 latency and actual token usage on the
test hardware. Do not tune on held-out labels; replace contaminated holdouts.
If gates fail, keep the release candidate and fix the cause rather than changing
labels to make a pass. ANN indexing is unnecessary at this corpus size.

`v1.0.0` requires F01–F15, passing SQLite and real PostgreSQL CI, actual local-model
evidence, restart/reindex checks, runbook and screenshots. Single-workspace v1
does not claim enterprise tenancy, customer use or a real external ticket provider.

Adapter reference: [Ollama embedding API](https://docs.ollama.com/api/embed).
