# Versioned indexing foundation and corpus replacement

The historical CORE02 foundation below is now part of the accepted v0.1.0 core.
Identity/document-granted local-model RAG and the operator interface are delivered
separately from the retained offline `/chat` path; see [RAG](RAG_RUNBOOK.md) and
[operator workflow](OPERATOR_WORKFLOW.md). Legacy knowledge routes remain operator
only and cannot edit identity-managed sources. The original setup/evidence retains
its source/platform labels.

```mermaid
flowchart LR
    Operator -->|POST /knowledge/documents| Versions[Immutable text version + pending job]
    Versions --> Worker[Separate index_worker.py process]
    Worker --> Model[Hash baseline OR local Ollama embeddings]
    Model --> Publish[Atomic chunks + vectors + ready pointer]
    Publish --> Status[Operator job and exact-source endpoints]
    Chat[Existing /chat] --> Legacy[Separate hash/extractive documents table]
```

## Clean, isolated demonstration

Install `requirements-dev.txt` in a Python 3.12+ virtual environment. The SQLite
demonstration uses a temporary database and synthetic text; it ignores `.env` and
all configured application databases. It ingests over the actual API, terminates
a claiming worker process, expires the lease, starts a new worker, checks exact
replay and builds a replacement while retaining the previous ready index.

```sh
python demo_indexing.py
```

With Docker running, this creates and stops its own uniquely named PostgreSQL/
pgvector container. It generates a transient database password internally, binds
only a random loopback port, and never attaches to a personal database:

```sh
python demo_indexing.py --postgres
```

Both commands use the labelled hash adapter. CI runs them as process-level
regressions in addition to the SQLite/PostgreSQL pytest jobs. Test adapters and
mocked transports are not real-model evidence.

## Explicit local-model setup and actual inference

Start the installed Ollama server, then download the public embedding model:

```sh
ollama serve
# Another terminal; model download is an explicit step (about 274 MB):
ollama pull nomic-embed-text:v1.5
python probe_local_models.py
python demo_indexing.py --postgres --backend ollama
```

The adapter permits only a local loopback HTTP server. It sends at most eight
600-character source chunks per call, uses the nomic `search_document:` prefix,
disables silent truncation, applies HTTP timeouts and validates vector count,
width and finite values. It verifies the installed model digest before and after
inference. Registration probes the actual vector width; a changed model digest
creates a different space and cannot silently consume old jobs/vectors.

The 9 November IST run is preserved in
[`model-readiness-2026-11-09.json`](model-readiness-2026-11-09.json) and
[`indexing-demo-2026-11-09.json`](indexing-demo-2026-11-09.json). It used Ollama
0.17.7, nomic-embed-text:v1.5 (768 dimensions) and PostgreSQL 17.11/pgvector on
Windows with an RTX 4070 Laptop GPU. Two actual embeddings had unit norms. The
real index demo stored four chunks per version at width 768, recovered a worker
process that exited with code 23, and completed exact replay/replacement checks.

An optional generation readiness probe was also executed against an already
installed `qwen3.5:9b` model. It returned `READY` for the fixed synthetic prompt,
with context 2048, temperature 0, seed 7 and a 32-token output budget. Digests,
actual token counts and observed duration are in the report. This is a smoke
check of inference availability, not a RAG answer-quality result or a latency
benchmark. To reproduce it, first explicitly install that model if needed:

```sh
python probe_local_models.py --generation-model qwen3.5:9b
```

No paid endpoint, external document service or private source is used. A smaller
generation model may be needed on other hardware; it requires a new recorded
probe and later answer/citation evaluation.

## Use the worker with the application

Follow the README's environment/key setup and start `python run.py`. The API and
worker must use the same `DATABASE_URL` (SQLite default or PostgreSQL). They use
the existing ignored `.env`; neither command prints credentials.

```sh
python index_worker.py register-space
python index_worker.py run
# For the actual local embedding space, in place of the hash worker:
python index_worker.py register-space --backend ollama
python index_worker.py run --backend ollama
```

`register-space` prints the space ID, model digest and measured dimensions.
Registration/setup may call the local model. Ingestion itself makes no model
calls: an operator sends this body to `POST /knowledge/documents` using the API
docs at `/docs` and their local operator bearer credential:

```json
{
  "source_key": "projector-manual",
  "title": "Synthetic equipment instructions",
  "body": "Projector repair requests require an approved operator ticket.",
  "space_id": "<64-character ID returned by register-space>"
}
```

Omit `space_id` for the hash space. The response is 202 with a stable job ID.
Use `GET /knowledge/jobs/{id}` for pending/running/ready/failed state and counts,
`GET /knowledge/documents/{document_id}` for desired/ready version pointers, and
`GET /knowledge/versions/{version_id}/chunks?space_id=...` for ready source spans.
`GET /knowledge/spaces` lists registered metadata. All require operator access;
user/anonymous requests are denied. Lease tokens are never returned by the API.

`python index_worker.py once` processes at most one eligible job. `--no-env`
disables `.env` loading for explicit environment-driven tools and isolated demos.

## Persistence, retries and boundaries

- Text is limited to 20,000 characters. Accepted text, including edge whitespace,
  is preserved exactly. Offsets count Unicode characters, not bytes/tokens.
  Fixed windows use 600 characters with 80 overlap; versions record that format.
- Stable source keys identify documents. Title/body/content/chunking identify an
  immutable version. Exact replay returns the same job; replaying an old version
  does not move a newer requested target backwards.
- Jobs are unique by version and embedding space. PostgreSQL claims use `FOR
  UPDATE SKIP LOCKED`; SQLite serializes claims with `BEGIN IMMEDIATE`.
- A normal lease lasts 300 seconds, renewed between batches. Restarted workers reclaim expired leases.
  Publication checks both the token and deadline, writes all chunks/vectors and
  the ready pointer in one transaction, and cannot replace a newer desired
  version with an older completion. There is no partial ready index on failure.
- The worker attempts a job at most three times with bounded backoff. Status
  records safe error categories, not exception bodies, prompts or credentials.
  Failed jobs stay visible; an operator requeue control is future work.
- The previous ready version stays queryable in its space during replacement.
  The learned-chat path filters grants before retrieval and rechecks grants/
  revocation when assembling an answer; it is separate from the offline path.

`storage.py` owns four checked migrations. Migration 1 adopts the original four
tables without deleting their rows; migration 2 adds the knowledge schema,
migration 3 adds identity/document permissions and migration 4 adds durable review
and ticket linkage. API
and worker startup serialize migration application. Applied checksums must match;
future changes require new migrations. Back up personal demo databases before
upgrading; automated tests use disposable databases only.

Useful checks:

```sh
python -m pytest -q
python evaluate_retrieval.py
```

The original 16 diagnostic results remain unchanged: 9/10 top-1, 4/6 appropriate
unsupported handoffs and 18/18 matching quotes. These diagnose the legacy hash
path; source matching is not a measure of model answer quality.


## Corpus replacement and replay — XF01

Source versions are shared across embedding spaces, while each source/space has
its own desired and ready pointers. The first enqueue of a (version, space) job
advances that space's desired target, even if the version already exists because
another space indexed it. Previously the target advanced only for a globally new
version: a second space could finish a replacement job but keep serving its old
ready index. The enqueue now controls target advancement, under the existing
document lock and transaction.

An exact existing-job replay returns the same job and does not retarget a later
submission. This identity is per space, not a global content timestamp. First
submission of known content to a different space is a new indexing request there.
There is no automatic synchronization between spaces or explicit rollback/requeue
control for already-indexed jobs in this increment.

Replacement preserves the previous ready corpus until atomic publication.
A failed publication after its ready-pointer update rolls back the pointer,
new chunks/vectors and ready-job status together. A retry can then publish the
replacement. Retrieval and source URLs remain grant-filtered throughout; old
chunk URLs cease to resolve once a new ready version supersedes them.

New regression coverage includes concurrent duplicate submissions, two independent
spaces, exact source spans at 1/600/601/1120/1121/20000 Unicode characters (including
emoji, combining accents and CRLF), restart/migration reinitialization, identical
content in separately granted documents, and a real database trigger failing the
final publication write. Applied migration 1–4 statements are unchanged; this
fix needs no schema rewrite.

The [20 November native report](corpus-regressions-2026-11-20.json) records
71 SQLite tests passing, two cross-space cases failing before the repair, and
all 16 offline diagnostic results exactly unchanged. Test adapters are deterministic.
A separate actual Ollama/nomic 768-dimensional SQLite worker crash/replay/replacement
demo and Qwen readiness probe pass; readiness is not RAG answer-quality evidence.
The current-commit CI separately runs the full suite on SQLite and pgvector plus
actual model/pgvector and app-process/browser workflows. Full held-out evaluation
and December v1 gates remain open.

## Lease renewal and retries — XF02

The worker renews its current lease before each batch (at most eight chunks)
and after the final batch, before attempting publication. Model calls remain
outside database write transactions. A long multi-batch job can finish without
using a retry while each individual adapter call remains within its lease.

```sh
python index_worker.py once --backend ollama --lease-seconds 300
python index_worker.py run --backend ollama --lease-seconds 300
```

The CLI accepts integer durations from 1 through 3600 seconds; default 300.
Programmatic claim/renew reject booleans, non-numbers, nonfinite values and
out-of-range durations before changing a job. Renewal locks the job row on
PostgreSQL; SQLite uses its existing transaction. Only the current running,
unexpired token can renew. The deadline never decreases, and renewal does not
increment attempts. Expired, replaced, pending or completed leases cannot revive.

There is no heartbeat during a blocked adapter call. Choose a lease longer
than the permitted individual call, including digest checks and model transport.
If a call outlives ownership, the worker stops before further batch inference;
its completed in-memory vectors cannot publish. An expired job can be reclaimed
by a new token, which re-embeds and atomically publishes a complete version.
The previous ready version remains available during failed replacement work.
Fencing protects publication; model calls may repeat after a crash/reclaim.

Explicit failures persist exponential backoff of 2/4/8 seconds for attempts 1/2/3.
Pending work cannot claim before its stored available-at time. The third failure
is terminal; a final expired lease is swept to failed by a subsequent claim.
Exact ingest replay returns that same job and does not reset attempts or revive
failed work. Explicit operator requeue remains future scope.

Fourteen new regression cases bring the native suite to 85, including a job
whose controlled-clock total exceeds its original lease, a competitor while
embedding is paused, exact expiry and stale-token renewal/failure/publication
denials. Controlled clocks and deterministic adapters test the lease contract;
they do not measure real-model speed. The existing actual-model process-crash
demo and current-commit real pgvector/model/browser CI remain separate evidence.
All four migrations and the offline 16-case diagnostic are unchanged.
See [native observations](lease-native-2026-11-24.json).
