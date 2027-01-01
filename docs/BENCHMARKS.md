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
