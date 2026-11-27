# Model-space compatibility and retrieval diagnostic — XF03

`Space.id` fingerprints backend, model, digest, integer dimensions and chunking
version. Index jobs/targets and stored vectors remain separate per space. A
different model/digest/dimension creates a separate index; unsupported chunking
requires an implemented reindex path. Dimensions reject booleans/floats and
values outside 1–4096. Other identity fields must be bounded nonempty strings.

`OllamaEmbedder` now accepts optional `expected_digest` (64 lowercase SHA-256
hex characters) and `expected_dimensions`. A wrong digest fails before an
embedding request. A wrong dimension fails the readiness vector check. Default
callers still snapshot the installed model metadata and check its digest around
every call. Query retrieval snapshots that space, rejects an adapter that changes
it during inference, and verifies the registered metadata before similarity
search. No metadata mismatch is treated as a valid score. Application output
continues to hand off safely on embedding failures; pins are not a migration.

## Reproduce the actual comparison

Install the existing requirements, start loopback Ollama and explicitly fetch the
public `nomic-embed-text:v1.5` model. Then run:

```sh
python compare_retrieval.py --expected-digest 0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f --expected-dimensions 768 --output artifacts/retrieval-comparison.json
```

Add `--postgres` for an owned disposable pgvector container, which is stopped on
exit. Otherwise the command creates and removes its own SQLite database. It
does not read `.env` or configured user/test databases. It uses the three public
synthetic manuals and the unchanged 16 development queries: ten answerable and
six unsupported. One additional synthetic canary is indexed in both spaces but
granted only to another identity; it must never enter comparison results.

Both adapters index the same immutable body chunks and versions, with identical
reader grants, queries, top-three retrieval and stable tie breaking. The report
records corpus/case hashes, model/space IDs, dimensions, ready targets and vector
counts, every query's ranked/filtered titles and scores, and all misses. The
original legacy `/chat` diagnostic is preserved separately: it embeds title plus
body and has its own excerpt/routing rules. It is not the shared versioned hash
path and must not be relabelled as a learned-model result.

The diagnostic separates top-three ranking before a cutoff from results at the
existing runtime cutoff 0.35. Cosine scales differ between algorithms, so an
identical cutoff is not a calibrated or universally fair operating point.

## Native development observations — 28 November

[Complete native report](retrieval-native-2026-11-28.json): Windows, actual local
Ollama 0.17.7, Nomic digest above and 768 dimensions. The hash space is the
existing 256-dimensional signed bag-of-words algorithm. Four shared versions
(three permitted manuals and the restricted canary) produce four vectors per
space, eight ready targets, with no cross-space reuse.

| Observation | Versioned hash | Nomic |
| --- | --- | --- |
| Top-1 before cutoff, answerable cases | 9/10 | 10/10 |
| Hit-at-3 before cutoff | 10/10 | 10/10 |
| Top-1 after runtime cutoff 0.35 | 4/10 | 10/10 |
| Hit-at-3 after cutoff | 4/10 | 10/10 |
| Unsupported queries with no retrieval candidate | 4/6 | 0/6 |

With only three permitted manuals, hit-at-3 is a coverage sanity check rather
than strong ranking evidence.

All six unsupported queries still receive Nomic candidates at this cutoff. This
measures candidate availability, not whether the full RAG system would answer or
hand off correctly. Generation, policy handoffs, answer support and citation
quality are not evaluated here. The preserved original legacy diagnostic still
records 9/10 top-1, 4/6 unsupported handoffs and 18/18 source-matching citations.
Its misses remain visible. No threshold was tuned and no held-out cases used.

Timings are one run in fixed hash-then-candidate order, including inference and
setup/cache effects. They are not a fair performance benchmark. These small,
already-known fixtures do not establish generalisation, production accuracy,
permission safety beyond the tested boundaries or full December acceptance.
The planned 40-case development/held-out evaluation remains a separate gate.

## Verification boundaries

Twenty compatibility cases cover model/backend/digest/dimension index identity,
wrong-space publication, unsupported chunking, live registered-metadata drift,
space changes during query inference and explicit adapter pins. Two diagnostic
cases verify repeatability/label checks, separated inventories and untouched
configured database sentinels. These adapter fixtures are not real inference.

Clean CI runs the full suite on SQLite and PG17/pgvector, and repeats this actual
Nomic/hash comparison in the real-model job. `actual-pgvector-rag` retains
`retrieval-comparison.json` alongside the existing actual cited-generation,
worker-crash/replay and Chromium/app-process-restart evidence. Those existing
gates remain required; retrieval-only success cannot replace them. Migrations
1–4, corpus fixtures, generation behavior and the legacy evaluator are unchanged.
