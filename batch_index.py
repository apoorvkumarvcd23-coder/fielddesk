"""Batch small documents across leased jobs without sharing publication state."""
from embeddings import EmbeddingError, validate_vectors
from knowledge import chunks_for


def run_batch(store, adapter, lease_seconds=300, jobs=8):
    if type(jobs) is not int or not 1 <= jobs <= 32:
        raise ValueError("Expected 1 to 32 jobs")
    space = adapter.space
    store.register_space(space)
    pending, results = {}, {}
    for _ in range(jobs):
        job = store.claim(space.id, lease_seconds)
        if job is None:
            break
        chunks = chunks_for(job['version_id'], job['version']['body'])
        pending[job['id']] = (job, chunks, [])

    def renew(key):
        if store.renew(pending[key][0], lease_seconds):
            return True
        results[key] = 'lease_lost'
        del pending[key]
        return False

    # Bound each model request independently of document length.
    work = [(k, c['text']) for k, (_, chunks, _) in pending.items() for c in chunks]
    for offset in range(0, len(work), 8):
        if not pending:
            break
        for key in list(pending):
            renew(key)
        batch = [(key, text) for key, text in work[offset:offset+8] if key in pending]
        if not batch:
            continue
        try:
            vectors = adapter.embed([text for _, text in batch])
            if adapter.space != space:
                raise EmbeddingError('model_changed')
            validate_vectors(vectors, len(batch), space.dimensions)
        except Exception as exc:
            code = str(exc) if isinstance(exc, EmbeddingError) else 'embedding_failed'
            for key in dict.fromkeys(k for k, _ in batch):
                job = pending.pop(key)[0]
                results[key] = 'retry_or_failed' if store.fail(job, code) else 'lease_lost'
            continue
        for (key, _), vector in zip(batch, vectors, strict=True):
            pending[key][2].append(vector)
        for key in dict.fromkeys(k for k, _ in batch):
            job, chunks, values = pending[key]
            if len(chunks) == len(values) and renew(key):
                ok = store.publish(job, space, chunks, values)
                results[key] = 'ready' if ok else 'lease_lost'
                del pending[key]
    if pending:
        raise RuntimeError('Unfinished chunks')
    return [{'job_id': k, 'outcome': outcome} for k, outcome in results.items()]
