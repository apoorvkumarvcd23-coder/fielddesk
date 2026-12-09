# Extractive generation cascade on a laptop

The paired Windows/Docker run used the same 20 frozen v2 questions, disposable
PostgreSQL/pgvector and Nomic embeddings for both arms. Ollama 0.40.16 ran with
an RTX 4070 Laptop GPU. First arm used Qwen 3.5 9B alone. The second tried
Qwen 3.5 4B and fell back to 9B if the answer was not an exact span in a
validated citation. Model digests and per-request trace counters are in the
[primary report](cascade-primary-laptop-2026-12-09.json) and the
[cascade report](cascade-routed-laptop-2026-12-09.json).

| Measure | 9B only | 4B → 9B |
| --- | ---: | ---: |
| Factually supported answers after reviewing all answerable cases | 5/12 | 12/12 |
| Correct handoffs on unknown/policy cases | 7/8 | 8/8 |
| Operational errors | 7 | 0 |
| Invalid citation IDs or quotes | 0 | 0 |
| Median chat time | 28.18 s | 6.51 s |
| p95 chat time | 90.64 s | 27.46 s |

Ten of the eighteen requests with generation counters completed on 4B alone.
Eight called the 9B fallback. Two policy handoffs did not call either model.
All twelve routed answers were compared with the expected facts and actual
quotes, including checking both clauses or conditions for multipart answers.
The primary run hit seven operational errors during model loading. This was
one ordered run per arm on a resource-constrained host. Its timing includes
timeouts, is sensitive to load order and is not evidence of a universal
latency improvement, token saving or model accuracy result. The existing
frozen questions had been used for release assessment before this comparison.

Reproduce with Ollama serving the three pinned models and Docker available:

```sh
python evaluate_frozen.py --version 2 --postgres --split heldout --confirm-heldout --output primary.json
python evaluate_frozen.py --version 2 --postgres --split heldout --confirm-heldout --fast-generation-model qwen3.5:4b --output cascade.json
```
