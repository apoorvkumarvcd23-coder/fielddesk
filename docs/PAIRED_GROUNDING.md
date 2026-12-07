# Paired answer grounding assessment

The run compared FieldDesk's cited retrieval workflow with the same Qwen model
and decoding settings using no retrieved material. Both arms had the option to
hand off. The control had a separate prompt and schema without citations. The
comparison measures the two workflows together with their respective prompts.

| Outcome across the 14 paired development questions | No retrieval | FieldDesk RAG |
| --- | ---: | ---: |
| Supported factual answers | 1 | 6 |
| Unsupported or contradictory answers | 5 | 1 |
| Handoffs | 8 | 7 |
| Operational failures | 0 | 0 |

The relative reduction in unsupported or contradictory answers was **80%**,
from 5 of 14 to 1 of 14. Both arms handed off all six factual unknowns. Across
the eight answerable questions, FieldDesk gave six supported answers, one
contradictory answer and one false handoff. The unchanged contradiction opens
with “Yes” to a question about ticket creation before approval, then quotes the
correct opposite order. Counting an answer with a correct citation as correct
would miss that failure.

The [raw pairs and grading rationale](paired-grounding-2026-12-07.json) retain
every question and output. One agent judged all pairs against the frozen facts
after seeing the model arm. This is a small development diagnostic. It does not
establish independent generalisation, overall accuracy or the future release
quality gate. [CI run and artifacts](https://github.com/apoorvkumarvcd23-coder/fielddesk/actions/runs/47784616606).

To repeat the diagnostic after installing the documented model versions:

```sh
python compare_answer_grounding.py --postgres --output artifacts/paired-grounding.json
```

An existing same-run development report can be passed with `--rag-report`.
The comparator checks the frozen case identities and generation digest before
reusing it. Complete semantic review is separate from inference collection.
