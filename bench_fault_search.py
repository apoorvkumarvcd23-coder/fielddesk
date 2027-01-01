"""Paired local ranking test on lookalike synthetic equipment manuals."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import secrets

from embeddings import HashEmbedder
from knowledge import KnowledgeStore, run_once
from rag import RagService, add_identity, set_grant
from storage import Database


def benchmark(root, n=100):
    db = Database(str(root / 'faults.db'))
    db.initialize()
    index = KnowledgeStore(db)
    adapter = HashEmbedder()
    index.register_space(adapter.space)
    reader = add_identity(db, 'reader', 'user', secrets.token_urlsafe(32))
    other = add_identity(db, 'other', 'user', secrets.token_urlsafe(32))
    queries = []
    for i in range(n):
        code = f'ERR-{1000+i}'
        device = ['projector', 'router', 'printer', 'scanner'][i % 4]
        action = ['check power', 'reset the adapter', 'check cables', 'restart the unit', 'contact support'][i % 5]
        body = f'For {device} error {code} record the asset tag and {action}.'
        for private in [False, True]:
            name = f'{device}-{i}-{int(private)}'
            job = index.ingest(name, f'{device} repair {code}', body, adapter.space.id)
            set_grant(db, job['document_id'], other if private else reader, True)
            if not private:
                for q in (f'{device} error {code}', f'How do I fix {code} on the {device}?',
                          f'{code} {device} repair steps'):
                    queries.append((q, job['document_id']))
    while result := run_once(index, adapter):
        assert result['outcome'] == 'ready'
    allowed = {doc for _, doc in queries}
    report = {}
    for hybrid in (False, True):
        service = RagService(db, adapter, hybrid=hybrid)
        first = top3 = 0
        for q, expected in queries:
            ids = [r['document_id'] for r in service.retrieve(reader, q)]
            assert set(ids) <= allowed
            first += ids[:1] == [expected]
            top3 += expected in ids
        report['bm25' if hybrid else 'vector'] = dict(queries=len(queries), top1=first, top3=top3)
    return report


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        print(json.dumps(benchmark(Path(tmp)), indent=2))
