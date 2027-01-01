from batch_index import run_batch
from embeddings import HashEmbedder
from knowledge import KnowledgeStore, chunks_for
from storage import Database
from rag import rerank_bm25


def test_partial_batch_failure_and_recovery(tmp_path):
    db = Database(str(tmp_path / "test.db"))
    db.initialize()
    now = [100.0]
    store = KnowledgeStore(db, clock=lambda: now[0])
    store.register_space(HashEmbedder.space)
    for i in range(10):
        store.ingest(f"key-{i}", f"manual {i}", f"test item {i}", HashEmbedder.space.id)
    class BadFirst(HashEmbedder):
        failed = False
        def embed(self, texts):
            if not self.failed:
                self.failed = True
                return []
            return super().embed(texts)
    states = [r['outcome'] for r in run_batch(store, BadFirst(), jobs=10)]
    assert states.count("ready") == 2 and states.count("retry_or_failed") == 8
    now[0] += 5
    assert [r['outcome'] for r in run_batch(store, HashEmbedder())] == ["ready"]*8
    assert run_batch(store, HashEmbedder()) == []


def test_dropped_lease_cannot_publish(tmp_path):
    db = Database(str(tmp_path / "test.db"))
    db.initialize()
    now = [100.0]
    store = KnowledgeStore(db, clock=lambda: now[0])
    store.register_space(HashEmbedder.space)
    body = "manual " * 900
    job = store.ingest("manual", "manual", body, HashEmbedder.space.id)
    class Slow(HashEmbedder):
        def embed(self, texts):
            now[0] += 10
            return super().embed(texts)
    assert run_batch(store, Slow(), lease_seconds=5)[0]['outcome'] == 'lease_lost'
    assert store.ready_chunks(job['version_id'], HashEmbedder.space.id) is None
    assert run_batch(store, HashEmbedder())[0]['outcome'] == 'ready'
    assert len(store.ready_chunks(job['version_id'], HashEmbedder.space.id)) == len(chunks_for(job['version_id'], body))


def test_rerank_preserves_ties_and_scores():
    rows = [dict(title="Error", text=f"check E-{i}", score=.9-i/10) for i in range(3)]
    assert rerank_bm25(rows, 'error') == rows
    assert rerank_bm25(rows, 'E-2') == [rows[2],rows[0],rows[1]]
