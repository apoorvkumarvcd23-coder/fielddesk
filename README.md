# FieldDesk

[Retrieval evaluation on 648 FiQA queries, permission tests and model routing](docs/BENCHMARKS.md)

**Local v1 evidence:** [runbook, held-out results and claim ledger](docs/LOCAL_RELEASE.md).

**4 December: frozen 24 development/16 held-out evaluation.** The versioned
protocol includes eight denial cases, immutable corpus/split hashes, every
response/error/miss and explicit held-out confirmation. Native retrieval and
CI model generation are labelled separately. See [commands, review and limits](docs/FROZEN_EVALUATION.md).

## December 2026 delivery

**28 November: explicit model pins and shared-corpus retrieval comparison.**
Adapters can require an exact digest/dimension, and retrieval rejects changed
space metadata before similarity search. The diagnostic compares actual Nomic
768-dimensional embeddings with the preserved hash path, recording rankings,
runtime-cutoff effects and all misses. The 16 known cases are development data,
not a held-out quality pass. See [results, commands and limits](docs/RETRIEVAL_COMPARISON.md).

**v0.1.0 core accepted — 18 November 2026.** See the [core acceptance and claim
ledger](docs/CORE_ACCEPTANCE.md) and [immutable release/CI ledger](https://github.com/apoorvkumarvcd23-coder/apoorvkumarvcd23-coder/blob/main/docs/CORE_RELEASES_2026-11-18.md).
Current main fixes cross-space corpus replacement and broadens Unicode,
duplicate-content and publication-rollback guarantees; see the
[indexing contract and regression evidence](docs/INDEXING_RUNBOOK.md#corpus-replacement-and-replay--xf01).
Held-out evaluation and full December v1.0.0 gates remain open.

**24 November: renewable fenced index leases.** Workers renew ownership between
embedding batches, stop further inference after losing a lease, and retain
atomic replacement/replay guarantees. Choose a bounded duration with
`index_worker.py once --lease-seconds 300`. See
[lease/retry contracts and checks](docs/INDEXING_RUNBOOK.md#lease-renewal-and-retries--xf02).

The current December v1 plan adds versioned knowledge, document permissions, durable indexing and an evaluated local-model path while retaining the working offline baseline.

See the [implementation plan and acceptance checks](docs/IMPLEMENTATION_PLAN.md).
The core demo target is **17 November 2026**; feature delivery and hardening
continue through **31 December 2026**. Completion requires verified evidence.

**CORE05 RAG slice:** seeded identity bearer tokens, explicit document grants,
learned query embeddings, permission-filtered retrieval and bounded local LLM
generation are now connected at `/rag/chat`. Citation IDs, exact quotes, source
offsets and current grants/versions are checked before returning an answer.
The actual local qwen3.5:9b demonstration answers, hands off unsupported questions,
denies restricted sources and handles model outage/timeout. See the
[RAG setup and API runbook](docs/RAG_RUNBOOK.md) and
[actual local evidence](docs/local-rag-2026-11-11.json). The separate actual-model CI
job checks learned pgvector retrieval on Linux/CPU and publishes its exact model,
digest and counter report. Check the [latest workflow result](https://github.com/apoorvkumarvcd23-coder/fielddesk/actions/workflows/tests.yml)
for PostgreSQL model verification; see the separate 17 November core audit above.

**CORE08 operator workflow:** the root interface now supports identity sign-in,
approved-text ingest/job status, permitted cited answers, explicit opt-in handoff
review, operator claim/resolution and human-proposed/approved tickets. Review
ownership, revisions, expiry/redaction and identity-bound ticket reads are tested.
See [interactive setup and clean isolated browser demo](docs/OPERATOR_WORKFLOW.md).
Actual local-model and real PostgreSQL CI evidence remain separately labelled.
The [16 November process-restart demonstration](docs/OPERATOR_WORKFLOW.md#full-app-process-restart--16-november-2026)
verifies fresh app processes, exact persisted review/ticket/job state and new
actual cited inference after restart on native SQLite and clean Linux/pgvector.
The 17 November core audit retains both platform labels; held-out evaluation follows later.

**CORE02 delivered:** versioned knowledge, exact source-offset chunks, durable
indexing jobs and a separate local-model embedding path. A real PostgreSQL/
pgvector run indexed 768-dimensional nomic vectors, recovered a crashed worker
process and replaced a version without duplicate chunks. The original `/chat`
and original HTML interface at `/baseline` retain the hash/extractive baseline.
The identity-bound RAG workspace uses a separate corpus and tokens. See the [indexing runbook](docs/INDEXING_RUNBOOK.md),
[claim/evidence ledger](docs/CLAIM_EVIDENCE.md) and
[actual local-model readiness report](docs/model-readiness-2026-11-09.json).

[![Tests](https://github.com/apoorvkumarvcd23-coder/fielddesk/actions/workflows/tests.yml/badge.svg)](https://github.com/apoorvkumarvcd23-coder/fielddesk/actions/workflows/tests.yml)

A small service-desk prototype that finds cited operating instructions and
requires operator approval before creating a ticket. Designed for a campus
equipment desk: a user asks about a broken projector, finds the relevant note,
and proposes a repair request without letting a chatbot execute arbitrary actions.

**Python · FastAPI · SQLite · optional PostgreSQL/pgvector · plain HTML/JS**

![Local prototype showing a cited equipment-repair answer](docs/demo.jpg)

## Try it locally

Python 3.12+. No model account, GPU or paid API is required.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python manage.py keys
python manage.py seed
python run.py
```

Open **http://127.0.0.1:8101/baseline** for this offline baseline. Copy `FIELDDESK_USER_KEY` from your ignored `.env`
into the access-key field. Ask **"How do I request a projector repair?"** and
inspect the source quotes. Propose a ticket, switch to the operator key, load
the operator queue and approve it. Repeating approval returns the same ticket.

Interactive API documentation: http://127.0.0.1:8101/docs. Use
`Authorization: Bearer <your-key>` on protected endpoints.

## Implemented

- Synthetic manual ingestion with content-hash deduplication.
- Deterministic 256-dimensional hashed bag-of-words retrieval with source IDs,
  titles and exact excerpt citations. Answers are extractive, not LLM-generated.
- Explicit human handoff and no-answer behavior.
- Separate user/operator keys; only operators ingest manuals or approve actions.
- Idempotent proposals, conflicting-key rejection, approval expiry and atomic
  ticket creation. Concurrent approvals create one ticket.
- Trace IDs, outcomes and elapsed time without storing chat text or keys.
- Local browser interface and automated failure/concurrency tests.
- Checked database migrations that adopt the old four-table layout without
  deleting documents or tickets; immutable versions and bounded Unicode chunks.
- Operator-only asynchronous knowledge ingestion/status/source endpoints, plus
  a separate worker with leases, fenced atomic publication and bounded retries.
- Separate model/digest/dimension/chunking spaces: learned vectors never reuse
  the existing 256-dimensional hash column. The old ready version remains active
  until its requested replacement finishes.

```mermaid
flowchart LR
    UI[Browser] --> API[FastAPI + key role]
    API --> R[Retrieve approved notes]
    R --> DB[(SQLite or Postgres / pgvector)]
    API --> A[Propose action]
    A --> P[Operator approves]
    P --> T[Atomic ticket creation]
```

## PostgreSQL / pgvector

SQLite is the zero-setup default. Its vectors are JSON and ranked in Python.
The PostgreSQL adapter stores `vector(256)` and runs exact cosine-distance
queries in PostgreSQL. Neither path pretends hash embeddings understand meaning.

```sh
docker compose up -d --wait
```

Add this line to `.env`, substituting the generated `POSTGRES_PASSWORD`:

```text
DATABASE_URL=postgresql://fielddesk:<your-generated-password>@127.0.0.1:5438/fielddesk
```

Run `python manage.py seed` and `python run.py` again. The health endpoint reports
`pgvector`. Keep `.env` private. `docker compose down` stops the optional DB.

## Tests

```sh
python -m pytest -q
```

Tests cover authentication/role boundaries, citations, unknown questions,
instruction-like document content, idempotent/conflicting proposals, concurrent
approval, expiry, missing tickets, trace privacy and persistence after restart.
CI runs SQLite and the real PostgreSQL/pgvector adapter. Locally, setting
`TEST_DATABASE_URL` runs the adapter suite against a **disposable** database;
tests truncate its four application tables. Never use a personal database.

New indexing checks also recreate their knowledge schema in a disposable
`*_test` database. They cover concurrent claims, process/lease recovery, source
offsets, model-space separation, failed publication rollback and version ordering.
CI additionally runs `python demo_indexing.py` (SQLite) and
`python demo_indexing.py --postgres` (a new disposable Docker database), both
with the deterministic hash adapter. Real Ollama evidence is recorded separately.

## Retrieval evaluation

```sh
python evaluate_retrieval.py
```

Evaluates 16 labelled synthetic questions through the chat API using a temporary
SQLite database, without changing your demo database or calling model services.
The current baseline retrieves the expected first source for 9/10 answerable
questions and correctly hands off 4/6 unsupported/escalation questions. All 18
returned citations match their sources, but correct quotes do not guarantee an
answer is relevant. See [the full evaluation and known misses](docs/retrieval-evaluation.md)
before comparing new embedding adapters. These are small development fixtures,
not production quality claims. `--fail-on-miss` enables a strict experimental gate;
the current baseline has known misses and intentionally fails that gate.

## Scope and tradeoffs

This is a **single-workspace local prototype**, not the complete future project
on the resume. The default path has no LLM, neural semantic embeddings, React,
tenant isolation, external ticket provider or production deployment. Handoff is
a UI response, not a staffed helpdesk. Keyword checks are not a general prompt
injection defense; document text cannot execute tools in this implementation.
Keys are shared role credentials, not individual identity or enterprise IAM.
Production needs identity/tenancy, rotation, quotas, migrations, retention and
deployment hardening. Large-document chunking and ANN tuning are future work.

The next meaningful experiment is a learned embedding/model adapter evaluated
against the same questions, not adding more frameworks. No quality, latency or
adoption improvements are claimed without measurements.

Synthetic fixtures only. No PwC, Stillwater or customer material is included.
