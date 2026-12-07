# Request limits, usage and trace lifetime

`POST /rag/chat` reserves a request atomically by identity and UTC minute. Each
identity can submit up to 30 questions in one minute. Additional requests return
HTTP 429 and a `Retry-After` value before waiting for the model. The quota covers
answerable questions, handoffs and requests that encounter model errors. The
existing one-generation-at-a-time Ollama semaphore remains a separate limit.

`GET /rag/usage` returns only the authenticated identity's last seven days of
observations, capped to the newest 1,000 traces. The p50 and p95 use nearest-rank
application elapsed time and include successful, handoff and error outcomes.
Token counts report model counters present in the returned traces. Responses
without counters remain represented in request totals. The endpoint displays
aggregate counts only and its response contains no questions or source text.

Expired observations cannot be opened through the trace API. New unlinked traces
are physically pruned in bounded batches during app activity. Reviews retain
their internal trace relationship for workflow audit, and expired or withdrawn
reviews have shared question text and source links removed. Pre-migration traces
have no known creation timestamp. Their ownership checks still apply and they
are excluded from the rolling usage statistics.

The frozen model evaluation captures actual `/rag/usage` output and compares its
request count with the collected cases. Do not interpret its mixed question
latencies as a production performance benchmark.
