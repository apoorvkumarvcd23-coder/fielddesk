"""Concurrent worker test using distinct disposable databases and offline embeddings."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import json

from batch_index import run_batch
from embeddings import HashEmbedder, embedding
from knowledge import KnowledgeStore, run_once
from storage import Database


class Counted(HashEmbedder):
    calls = 0

    def embed(self, texts):
        self.calls += 1
        return super().embed(texts)


def bench(path, batch, count=320, workers=4):
    db = Database(str(path))
    db.initialize()
    store = KnowledgeStore(db)
    store.register_space(HashEmbedder.space)
    for i in range(count):
        store.ingest(f'kb-{i}', f'Manual {i}', f'Equipment {i} check cable.', HashEmbedder.space.id)
    barrier = Barrier(workers)
    def worker(i):
        adapter = Counted()
        barrier.wait(timeout=30)
        done = []
        while True:
            if batch == 1:
                result = run_once(store, adapter)
                results = [result] if result else []
            else:
                results = run_batch(store, adapter, jobs=batch)
            if not results:
                return adapter.calls, done
            assert all(r['outcome'] == 'ready' for r in results)
            done.extend(r['job_id'] for r in results)
    with ThreadPoolExecutor(workers) as pool:
        stats = list(pool.map(worker, range(workers)))
    ids = [job for _, group in stats for job in group]
    assert len(ids) == len(set(ids)) == count
    with db.connect() as conn:
        rows = db.run(conn, """SELECT c.text,e.embedding FROM document_chunks c
            JOIN chunk_embeddings e ON e.chunk_id=c.id
            JOIN index_targets t ON t.ready_version_id=c.version_id""", ()).fetchall()
        assert len(rows) == count and all(json.loads(r['embedding']) == embedding(r['text']) for r in rows)
    return dict(calls=sum(s[0] for s in stats), workers=[len(s[1]) for s in stats], verified=len(rows))


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        for batch in (1, 8):
            print(batch, bench(Path(tmp)/f'{batch}.db', batch), flush=True)
