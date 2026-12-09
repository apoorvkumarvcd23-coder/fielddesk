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

## Hosted CPU repetition

[GitHub Actions run 48289075607](https://github.com/apoorvkumarvcd23-coder/fielddesk/actions/runs/48289075607)
ran both arms sequentially on one Ubuntu 24.04 CPU worker with Ollama 0.40.16
and disposable PostgreSQL/pgvector. Both arms used the same frozen v2 cases,
embedding digest and 9B digest. The reports are archived here for reproduction:
[9B only](cascade-primary-hosted-2026-12-09.json) and
[4B with fallback](cascade-routed-hosted-2026-12-09.json).

| Measure | 9B only | 4B → 9B |
| --- | ---: | ---: |
| Supported answers after reviewing all answerable cases | 9/12 | 12/12 |
| Correct handoffs | 8/8 | 8/8 |
| Operational errors, invalid citations, canary leaks | 0, 0, 0 | 0, 0, 0 |
| Median chat time | 40.43 s | 39.19 s |
| p95 chat time | 81.19 s | 111.63 s |
| Observed prompt tokens | 8,047 | 11,824 |
| Observed generated tokens | 1,159 | 1,613 |

The 4B route completed ten of eighteen generation requests on its own, as
in the laptop run. Eight requests used both models. Two policy cases used
neither. The three primary-only false handoffs concerned fragile records,
printer jam details and poster pickup. In the routed run their answers
matched the predetermined facts and quotes. One open-label reviewer checked
all answerable outputs from both arms. These measurements reuse an already
evaluated fixed question set. The p95 is the nearest-rank statistic over
the same twenty chat requests and includes both calls on fallback. On this
host tail latency was higher and token counters increased with the cascade.
Leave the cascade opt-in and measure it on the intended runtime.
