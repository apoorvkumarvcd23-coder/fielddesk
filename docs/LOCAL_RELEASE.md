# FieldDesk local release verification

FieldDesk is a single-workspace help desk with a FastAPI app, a separate durable indexing worker and local Ollama. PostgreSQL and pgvector are the primary learned retrieval path. SQLite supports the bounded fallback. The release covers document ingestion, source-scoped grounded answers, review and explicit ticket creation.

## Run it from a clean checkout

Follow the [operator setup](OPERATOR_WORKFLOW.md#interactive-setup) to generate credentials, start PostgreSQL with Docker Compose, install the documented local models, seed synthetic documents, and start the app and worker separately. Use the same local database configuration in both processes. Generated credentials and working databases stay local. The [RAG runbook](RAG_RUNBOOK.md) covers model verification and the [indexing runbook](INDEXING_RUNBOOK.md) explains lease recovery.

## Claim ledger

| Claim | Verification |
|---|---|
| Direct answers use the actual local model and PostgreSQL vectors | Actual learned/cited inference plus model version/digest and pinned embedding dimensions in the CI artifact |
| Source permissions are current | Eight HTTP denial classes, an excluded synthetic canary in retrieval and prompts, revocation after prompt assembly and read-time checks on links |
| Worker and web application recover separately | Deliberate worker stop and second attempt, explicit clean app-process restarts, persisted version/review/ticket checks and browser evidence |
| Humans approve ticket creation | Known and unknown questions through the Chromium workflow, role-scoped review and explicit approval before creating the ticket |
| Bounded telemetry tracks usage | Owner-scoped request/quota, token and latency counters with seven-day pruning of older unlinked current traces |
| Factual support was evaluated independently of quote membership | Paired development benchmark and separate frozen release assessment, with manually judged evidence and failure cases retained |

## Interpret measurements

The [paired assessment](PAIRED_GROUNDING.md) compares the configured RAG workflow against the same generation model and decoding parameters without retrieved context. The 80% reduction in unsupported or contradictory answers is measured on fourteen synthetic development pairs (five to one). The distinct freeze below provides release-specific retrieval, handoff and security evidence.

## Held-out assessment

The [frozen v2 corpus](../fixtures/evaluation-v2/freeze.json) was committed as
`ba95c09` before inference. [CI run 47789902100](https://github.com/apoorvkumarvcd23-coder/fielddesk/actions/runs/47789902100)
ran 129 tests each on SQLite and PostgreSQL. Linux x86-64 hosted CPU inference used
Ollama 0.40.16, actual PostgreSQL/pgvector, Nomic 768-dimensional embeddings
and Qwen 3.5 9B with the full digests recorded in the raw reports.

| Measure | Observed |
|---|---:|
| Expected source among first three hits | 12/12 |
| Supported generated answers | 10/12 answerable, 10/10 returned |
| False handoffs | 2/12 answerable |
| Correct handoffs | 8/8, including 6 unknown and 2 explicit policy cases |
| Structurally valid citation IDs and quotes | 10/10 |
| Separate HTTP denials | 8/8 |
| Restricted canary leaks | 0 |
| Held-out request p50 and p95 | 23.18 s and 49.86 s on the hosted CPU test |
| Returned prompt and output token counts | 8,047 and 1,254 across 18 calls with counters |

One open-label review compared all twelve predetermined answerable cases with the
frozen facts and actual quotes, including the ten generated answers. Both false
handoffs had the expected source retrieved. They asked where posters were picked
up and whether fragile records could leave the reading room. The long CPU inference
tail limits interactivity on this test host. These twenty synthetic cases are a
small procedural holdout. Four sources were visible, so hit-at-3 is a coverage check.

[Raw answers and timings](evidence/2026-12-07/frozen-v2-heldout.json) ·
[Denials](evidence/2026-12-07/frozen-v2-denials.json) ·
[All twelve manual judgments](evidence/2026-12-07/manual-support-review.json) ·
[Approved synthetic ticket screenshot](evidence/2026-12-07/approved-review.png)

The actual worker crashed with exit 23, was reclaimed and completed on retry.
Exact replay did not duplicate chunks. The browser workflow retained exactly
one ticket and the same review/job state through distinct app processes and
then produced a fresh cited answer. Both a closed generation connection and a
1 ms transport deadline safely handed off.

![Cited answer with permission-scoped source and synthetic content](evidence/2026-12-07/cited-answer.png)


## Operating limits

The local reproduction uses public models and synthetic sources. The reasoning only covers the measured corpus and runtime. Source-based thresholds do not guarantee semantic correctness. The single-workspace project leaves multi-instance quota coordination, production operations, external ticket integrations and larger independent evaluation outside this release.
