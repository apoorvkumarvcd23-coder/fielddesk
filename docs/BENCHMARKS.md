# Retrieval quality and access control
1 January 2027

Across 648 labelled test questions, BM25 retrieved at least one relevant passage in the first five results for 241 questions. TF-IDF cosine did so for 174. Combining both ranked lists improved on the cosine baseline but fell short of BM25.

| Retrieval method | Questions with a hit at 5 | Mean Recall@5 | MRR@5 |
|---|---:|---:|---:|
| TF-IDF cosine | 174 | .1567 | .1866 |
| BM25 rerank of up to 32 cosine candidates | 237 | .2203 | .2650 |
| Independent BM25 | 241 | .2222 | .2681 |
| Reciprocal rank fusion | 231 | .2128 | .2328 |

[Raw metrics and per-query scores](fiqa.json) · [Evaluation code](../bench_fiqa.py) · [Service](../rag.py)

## Permission tests on 100,000 synthetic documents

In a separate PostgreSQL 17 and pgvector run, 1,000 reader identities each had grants for 100 synthetic records. The first 500 readers issued one targeted query each. All 512 returned rows belonged to the requesting reader. After revoking the first result for every tenth reader, none of 50 follow-up probes returned the revoked document or another reader's content. Median query time was 56.89 ms and p95 was 73.49 ms, including connection setup for each request. The requests were sequential.

The [test fixture](../bench_scoped.py) bulk-loads ready versions with deterministic hash vectors and a partial index on active grants. This checks the service's retrieval method, excluding HTTP authentication, document ingestion and answer generation. Each query includes a unique identifier. These cases measure permission enforcement under controlled conditions, not semantic relevance. [Raw counters](scoped.json)

The first run stopped at reader 120. The two tokens in its query cancelled in the signed hash vector. The empty vector caused retrieval to return before keyword search ran. Fusion now uses the permitted lexical candidates in this case. Regression tests cover both database backends and revocation. The reported measurements come from the full rerun on a fresh database.

To reproduce, set SCOPED_TEST_DSN to a fresh, disposable pgvector database and run `python bench_scoped.py` with the project dependencies. The fixture creates tables and persists test data, so discard the test database afterwards.

## Reproduce the offline comparison

Use Python 3.12 and the project requirements. Download the [BEIR FiQA archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip) from the [BEIR collection](https://github.com/beir-cellar/beir).

```sh
python -m pip install -r requirements-dev.txt numpy==2.6.0 scipy==1.18.1 scikit-learn==1.10.0
python bench_fiqa.py fiqa.zip
python -m pytest -q tests/test_fusion.py tests/test_batch_index.py tests/test_cascade_gate.py
```

The runner checks the archive identity and uses all 57,638 documents and the test relevance judgements. It compares sparse text representations. A hit means at least one labelled result. Recall averages the proportion of each question's relevant documents recovered. The combined timing covers all four arms together. No model generated answers in this experiment.

## Service behaviour

Set FIELDDESK_FUSION=1 to enable two candidate lists. Both check the active identity, document grants and ready version. PostgreSQL uses native full-text ranking and pgvector. SQLite uses token matching and BM25 alongside cosine. Both merge up to 32 results per list using reciprocal rank fusion with k=60, then return up to three. Lexical rescue can admit results below the vector threshold. Evaluate relevance before enabling it. The offline comparison does not measure neural embedding quality or the deployed service.

The new tests exercised SQLite and PostgreSQL with pgvector, including revocation before publication, a document for a different reader and a strict vector threshold. Use a disposable FUSION_TEST_DSN for the PostgreSQL tests. No public corpus or user text is needed for the permission checks.

[Previous hosted generation evidence](GENERATION_CASCADE_BENCHMARK.md) records supported answers rising from 9/12 to 12/12 on 20 synthetic cases. On the same CPU run p95 latency rose from 81.19 to 111.63 seconds. The optional FIELDDESK_BYPASS_COMPLEX=1 sends long or multipart questions directly to the primary model when a fast model is configured. This heuristic has a routing unit test only. A fresh paired model evaluation is needed to establish any latency or quality effect. [Indexing and failure tests](SYSTEMS_VALIDATION_2027-01-01.md) cover a separate synthetic benchmark.
