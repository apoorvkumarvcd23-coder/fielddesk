"""Permission matrix and structured-output failures; adapters here are deterministic."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from fastapi.testclient import TestClient
import pytest

from app import create_app
from embeddings import EmbeddingError, HashEmbedder, OllamaEmbedder
from generation import OllamaGenerator, citation_schema
from knowledge import run_once
from rag import TRACE_RETENTION_SECONDS, add_identity, set_grant
from storage import Database


class FakeGenerator:
    def __init__(self):
        self.seen = []
        self.callback = None
        self.output = None

    def generate(self, question, evidence):
        self.seen.append(copy.deepcopy(evidence))
        if self.callback:
            self.callback()
        result = self.output or {'handoff': False, 'answer': 'A projector repair needs a service ticket.',
                                'citations': [{'chunk_id': evidence[0]['id'], 'quote': evidence[0]['text']}]}
        return result, {'model': 'test-only-not-real-inference', 'eval_count': 12}


@pytest.fixture
def rig(tmp_path):
    url = os.getenv('TEST_DATABASE_URL', str(tmp_path / 'rag.db'))
    db = Database(url)
    if db.postgres:
        from psycopg.conninfo import conninfo_to_dict
        assert conninfo_to_dict(url)['dbname'].endswith('_test')
    db.initialize()
    if db.postgres:
        with db.connect() as conn:
            conn.execute('TRUNCATE documents,actions,tickets,traces,rag_traces,document_grants,document_permissions,rag_identities,index_jobs,chunk_embeddings,document_chunks,index_targets,document_versions,knowledge_documents,embedding_spaces CASCADE')
    generator = FakeGenerator()
    app = create_app(url, 'fixture-user', 'fixture-operator', HashEmbedder(), generator)
    store = app.state.knowledge
    actors = {}
    for name, role in [('alice','user'), ('bob','user'), ('operator','operator'), ('admin','admin')]:
        token = 'synthetic-test-token-for-' + name
        actors[name] = {'id': add_identity(db, name, role, token), 'headers': {'Authorization': 'Bearer ' + token}}
    public = store.ingest('projector', 'Synthetic repair manual', 'Projector repair requires a service ticket before technician assignment.')
    private = store.ingest('restricted', 'Restricted marker', 'Projector repair restricted secret marker VIOLET-927 must not reach Alice.')
    while run_once(store, HashEmbedder()):
        pass
    set_grant(db, public['document_id'], actors['alice']['id'], True)
    set_grant(db, private['document_id'], actors['bob']['id'], True)
    with TestClient(app) as client:
        yield client, app, generator, actors, public, private


def ask(rig, name='alice', **payload):
    client, _, _, actors, *_ = rig
    return client.post('/rag/chat', headers=actors[name]['headers'],
                       json={'message': 'projector repair service ticket', **payload})


def test_permitted_answer_has_exact_offsets_and_filters_before_prompt(rig):
    client, app, generator, actors, public, private = rig
    result = ask(rig).json()
    assert not result['handoff'] and result['reason'] == 'answered'
    cite = result['citations'][0]
    assert cite['document_id'] == public['document_id']
    assert all(row['document_id'] != private['document_id'] for row in generator.seen[0])
    assert 'VIOLET' not in json.dumps(generator.seen)
    source = client.get('/rag/chunks/' + cite['chunk_id'], params={'space_id': cite['space_id']},
                        headers=actors['alice']['headers']).json()
    assert source['text'][cite['start_offset']:cite['end_offset']] == cite['quote']
    assert client.get('/rag/traces/' + result['trace_id'], headers=actors['alice']['headers']).status_code == 200


@pytest.mark.parametrize('headers', [{}, {'Authorization': 'Bearer invalid'},
                                   {'Authorization': 'Bearer fixture-operator'}])
def test_denial_unauthenticated_and_legacy_keys_cannot_access_rag(rig, headers):
    assert rig[0].post('/rag/chat', headers=headers, json={'message': 'repair'}).status_code == 401


def test_denial_user_cannot_ingest_read_jobs_or_change_grants(rig):
    client, _, _, actors, public, _ = rig
    headers = actors['alice']['headers']
    assert client.post('/rag/documents', headers=headers, json={
        'title':'x', 'body':'x', 'source_key':'x'}).status_code == 403
    assert client.get('/rag/jobs/' + public['id'], headers=headers).status_code == 403
    assert client.put(f"/rag/documents/{public['document_id']}/grants/{actors['bob']['id']}",
                      headers=headers, json={'enabled': True}).status_code == 403
    assert client.put(f"/rag/documents/{public['document_id']}/enabled", headers=headers,
                      json={'enabled': False}).status_code == 403


def test_denial_cross_owner_source_wrong_space_and_trace(rig):
    client, app, _, actors, public, private = rig
    chunk = app.state.knowledge.ready_chunks(private['version_id'], private['space_id'])[0]
    assert client.get('/rag/chunks/' + chunk['id'], headers=actors['alice']['headers'],
                      params={'space_id':private['space_id']}).status_code == 404
    result = ask(rig).json()
    assert client.get('/rag/chunks/' + result['citations'][0]['chunk_id'], headers=actors['alice']['headers'],
                      params={'space_id':'f'*64}).status_code == 404
    assert client.get('/rag/traces/' + result['trace_id'], headers=actors['bob']['headers']).status_code == 404


@pytest.mark.parametrize('name', ['operator', 'admin'])
def test_denial_roles_do_not_implicitly_grant_document_read(rig, name):
    result = ask(rig, name).json()
    assert result['handoff'] and not result['citations'] and not rig[2].seen


def test_denial_client_cannot_impersonate_role_or_identity(rig):
    assert ask(rig, role='admin').status_code == 422
    assert ask(rig, identity_id=rig[3]['bob']['id']).status_code == 422
    assert rig[0].get('/knowledge/spaces', headers=rig[3]['alice']['headers']).status_code == 401


@pytest.mark.parametrize('change', ['grant', 'document', 'identity', 'version'])
def test_denial_revocation_or_replacement_during_generation_never_releases_answer(rig, change):
    _, app, generator, actors, public, _ = rig
    db = app.state.db
    def revoke():
        if change == 'grant':
            set_grant(db, public['document_id'], actors['alice']['id'], False)
        elif change == 'version':
            app.state.knowledge.ingest('projector', 'Replacement', 'Replacement projector repair service ticket policy.')
            run_once(app.state.knowledge, HashEmbedder())
        else:
            with db.connect() as conn:
                if change == 'document':
                    db.run(conn, 'UPDATE document_permissions SET enabled=0 WHERE document_id=?', (public['document_id'],))
                else:
                    db.run(conn, 'UPDATE rag_identities SET enabled=0 WHERE id=?', (actors['alice']['id'],))
    generator.callback = revoke
    result = ask(rig).json()
    assert result['handoff'] and result['reason'] == 'permission_changed' and not result['citations']
    assert 'A projector repair needs' not in result['answer']
    if change == 'identity':
        assert ask(rig).status_code == 401


@pytest.mark.parametrize('output', [
    {'handoff':False,'answer':'Invented','citations':[{'chunk_id':'unknown','quote':'invented quote'}]},
    {'handoff':False,'answer':'Invented','citations':[]},
    {'handoff':False,'answer':'Invented','citations':[{'chunk_id':[], 'quote':'invented quote'}]},
    {'handoff':'false','answer':'Invented','citations':[]},
    {'handoff':False,'answer':'Invented','citations':[], 'tool':'approve'},
])
def test_invalid_structured_output_is_never_an_answer(rig, output):
    rig[2].output = output
    result = ask(rig).json()
    assert result['handoff'] and not result['citations'] and 'Invented' not in result['answer']


def test_fabricated_quote_and_busy_outage_handoff_without_query_logging(rig):
    _, app, generator, actors, public, _ = rig
    cid = app.state.knowledge.ready_chunks(public['version_id'], public['space_id'])[0]['id']
    generator.output = {'handoff': False, 'answer':'Unsupported text',
                        'citations':[{'chunk_id':cid,'quote':'This quote does not exist.'}]}
    assert ask(rig).json()['reason'] == 'invalid_citations'
    def unavailable():
        raise EmbeddingError('model_unavailable')
    generator.callback = unavailable
    assert ask(rig).json()['reason'] == 'model_unavailable'
    with app.state.db.connect() as conn:
        rows = app.state.db.run(conn, 'SELECT * FROM rag_traces WHERE identity_id=?', (actors['alice']['id'],)).fetchall()
    assert all('projector repair service ticket' not in json.dumps(dict(row)) for row in rows)


def test_revoking_uncited_prompt_source_suppresses_the_whole_answer(rig):
    _, app, generator, actors, public, private = rig
    store = app.state.knowledge
    actor = actors['alice']['id']
    set_grant(store.db, private['document_id'], actor, True)
    app.state.rag.threshold = -1  # Force both legitimately granted chunks into this race fixture.
    chunk = store.ready_chunks(public['version_id'], public['space_id'])[0]
    generator.output = {'handoff': False, 'answer': 'VIOLET-927',
                        'citations': [{'chunk_id': chunk['id'], 'quote': chunk['text']}]}
    generator.callback = lambda: set_grant(store.db, private['document_id'], actor, False)
    result = ask(rig).json()
    assert {r['document_id'] for r in generator.seen[0]} == {public['document_id'], private['document_id']}
    assert result['reason'] == 'permission_changed' and result['citations'] == []
    assert 'VIOLET-927' not in result['answer']


def test_owner_trace_filters_chunk_ids_after_revocation(rig):
    client, app, _, actors, public, _ = rig
    answer = ask(rig).json()
    path = '/rag/traces/' + answer['trace_id']
    headers = actors['alice']['headers']
    assert json.loads(client.get(path, headers=headers).json()['metadata'])['chunk_ids']
    set_grant(app.state.db, public['document_id'], actors['alice']['id'], False)
    result = client.get(path, headers=headers).json()
    assert json.loads(result['metadata'])['chunk_ids'] == []
    assert result['outcome'] == 'answered'


def test_usage_is_actor_scoped_and_expired_unlinked_traces_are_pruned(rig):
    client, app, _, actors, *_ = rig
    trace = ask(rig).json()['trace_id']
    alice, bob = (actors[name]['headers'] for name in ('alice', 'bob'))
    stats = client.get('/rag/usage', headers=alice).json()
    assert stats['answered'] == stats['requests_observed'] == 1
    assert stats['output_tokens_observed'] == 12 and stats['p95_ms'] >= 0
    assert 'projector' not in json.dumps(stats)
    assert client.get('/rag/usage', headers=bob).json()['requests_observed'] == 0
    with app.state.db.connect() as conn:
        app.state.db.run(conn, 'UPDATE rag_trace_observations SET finished_at=? WHERE trace_id=?',
                         (time.time() - TRACE_RETENTION_SECONDS - 10, trace))
    assert client.get('/rag/usage', headers=alice).json()['requests_observed'] == 0
    assert client.get('/rag/traces/' + trace, headers=alice).status_code == 404


def test_question_quota_denies_before_inference_and_resets_on_next_minute(rig, monkeypatch):
    client, app, generator, actors, *_ = rig
    now = time.time()
    actor = actors['alice']['id']
    reserve = app.state.rag.reserve_request
    for _ in range(30):
        reserve(actor, now)
    monkeypatch.setattr(app.state.rag, 'reserve_request', lambda identity, _: reserve(identity, now))
    denied = ask(rig)
    assert denied.status_code == 429 and int(denied.headers['Retry-After']) > 0
    assert not generator.seen
    assert client.get('/rag/usage', headers=actors['bob']['headers']).json()['requests_observed'] == 0
    reserve(actor, now + 60)


@pytest.mark.parametrize('output', [
    {'handoff': True, 'answer': 'discard this', 'citations': []},
    {'handoff': True, 'answer': '', 'citations': {}},
    {'handoff': True, 'answer': '', 'citations': [{'chunk_id': 'unexpected', 'quote': 'source'}]},
    {'handoff': False, 'answer': ' ' * 1200 + 'text', 'citations': []},
])
def test_response_grammar_is_enforced_even_if_the_adapter_bypasses_it(rig, output):
    rig[2].output = output
    result = ask(rig).json()
    assert result['handoff'] and result['reason'] == 'invalid_generation'
    assert result['citations'] == []


@pytest.mark.parametrize('ambiguous', [
    '{"handoff": true, "handoff": false, "answer": "x", "citations": []}',
    '{"handoff": false, "answer": "x", "citations": [{"chunk_id": "a", "chunk_id": "b"}]}',
    '[{"handoff": true, "answer": "", "citations": []}]',
], ids=['duplicate-outcome', 'duplicate-citation-id', 'non-object'])
def test_ollama_rejects_ambiguous_json_and_releases_the_generation_slot(monkeypatch, ambiguous):
    replies = iter([ambiguous, '{"handoff": true, "answer": "", "citations": []}'])

    def request(self, path, payload=None):
        if path == '/api/tags':
            return {'models': [{'name': self.model, 'digest': 'fixed-digest'}]}
        return {'done': True, 'response': next(replies)}

    monkeypatch.setattr(OllamaEmbedder, '_request', request)
    generator = OllamaGenerator()
    evidence = [{'id': 'chunk', 'text': 'Synthetic repair note.'}]
    with pytest.raises(EmbeddingError, match='invalid_generation'):
        generator.generate('repair', evidence)
    result, _ = generator.generate('repair', evidence)
    assert result == {'handoff': True, 'answer': '', 'citations': []}


def test_query_prefix_and_generation_transport_budgets(monkeypatch):
    calls = []
    def request(self, path, payload=None):
        calls.append((path,payload))
        if path == '/api/tags':
            return {'models':[{'name':self.model,'digest':'fixed-digest'}]}
        if path == '/api/embed':
            return {'embeddings':[[1.0,0.0] for _ in payload['input']]}
        return {'done': True, 'response':json.dumps({'handoff':True,'answer':'','citations':[]}), 'eval_count':4}
    monkeypatch.setattr(OllamaEmbedder, '_request', request)
    adapter = OllamaEmbedder()
    assert adapter.embed_query('repair') == [1.0,0.0]
    assert any(p and p.get('input') == ['search_query: repair'] for _,p in calls)
    generator = OllamaGenerator()
    generator.generate('repair', [{'id':'chunk','text':'Synthetic repair note.'}])
    payload = calls[-2][1]
    assert payload['stream'] is False and payload['think'] is False
    assert payload['options']['num_ctx'] == 4096 and payload['options']['num_predict'] == 400
    answered, handoff = payload['format']['anyOf']
    variants = answered['properties']['citations']['items']['anyOf']
    assert answered['properties']['citations']['minItems'] == 1
    assert answered['properties']['handoff']['enum'] == [False]
    assert handoff['properties']['handoff']['enum'] == [True]
    assert handoff['properties']['citations']['maxItems'] == 0
    assert variants[0]['properties']['chunk_id']['enum'] == ['chunk']
    assert variants[0]['properties']['quote']['enum'] == ['Synthetic repair note.']
    with pytest.raises(ValueError):
        OllamaGenerator(base_url='https://external.invalid')
    with pytest.raises(EmbeddingError, match='prompt_budget'):
        generator.generate('長'*2000, [{'id':'chunk','text':'Synthetic repair note.'}])
    generator.lock.acquire()
    try:
        with pytest.raises(EmbeddingError, match='model_busy'):
            generator.generate('repair', [])
    finally:
        generator.lock.release()


def test_generated_identity_setup_replays_without_token_rotation_or_plaintext_storage(tmp_path):
    environment = {**os.environ, 'DATABASE_URL': str(tmp_path / 'identities.db')}
    script = Path(__file__).resolve().parents[1] / 'rag_manage.py'
    command = [sys.executable, str(script), 'identities']
    first = subprocess.run(command, cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    path = tmp_path / 'credentials.json'
    initial = path.read_bytes()
    credentials = json.loads(initial)
    second = subprocess.run(command, cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert second.returncode == 0 and path.read_bytes() == initial
    with Database(environment['DATABASE_URL']).connect() as conn:
        stored = [dict(row) for row in conn.execute('SELECT * FROM rag_identities').fetchall()]
    for account in credentials.values():
        assert len(account['token']) >= 32
        assert account['token'] not in first.stdout + second.stdout + json.dumps(stored)
    assert len(stored) == 4 and {row['role'] for row in stored} == {'user','operator','admin'}


def test_citation_grammar_contains_only_exact_request_evidence_without_mutating_base():
    evidence = [{'id':'allowed-1','text':'Room café instructions. Record the fault description.'},
                {'id':'allowed-2','text':'Another approved source span.'}]
    schema = citation_schema(evidence)
    for variant, row in zip(schema['anyOf'][0]['properties']['citations']['items']['anyOf'], evidence):
        assert variant['properties']['chunk_id']['enum'] == [row['id']]
        assert all(quote in row['text'] for quote in variant['properties']['quote']['enum'])
    assert 'allowed-1' not in json.dumps(citation_schema([evidence[1]]))
    with pytest.raises(EmbeddingError, match='invalid_citations'):
        citation_schema([{'id':'tiny', 'text':'short'}])


def test_equal_content_in_distinct_documents_keeps_source_ids_and_grants_separate(rig):
    client, app, generator, actors, public, _ = rig
    store = app.state.knowledge
    body = store.ready_chunks(public['version_id'], public['space_id'])[0]['text']
    clone = store.ingest('second-projector-source', 'Synthetic repair manual', body)
    assert run_once(store, HashEmbedder())['outcome'] == 'ready'
    set_grant(store.db, clone['document_id'], actors['bob']['id'], True)
    assert clone['document_id'] != public['document_id'] and clone['version_id'] != public['version_id']
    clone_chunk = store.ready_chunks(clone['version_id'], clone['space_id'])[0]
    first_chunk = store.ready_chunks(public['version_id'], public['space_id'])[0]
    assert clone_chunk['text'] == first_chunk['text'] and clone_chunk['id'] != first_chunk['id']
    assert {row['document_id'] for row in app.state.rag.retrieve(actors['alice']['id'], 'projector repair service ticket')} == {public['document_id']}
    assert client.get('/rag/chunks/' + clone_chunk['id'], headers=actors['alice']['headers'],
                      params={'space_id': clone['space_id']}).status_code == 404
    assert client.get('/rag/chunks/' + clone_chunk['id'], headers=actors['bob']['headers'],
                      params={'space_id': clone['space_id']}).status_code == 200


def test_database_failure_after_ready_pointer_update_preserves_authorized_corpus_and_recovers(rig):
    client, app, _, actors, public, _ = rig
    store = app.state.knowledge
    query = 'projector repair service ticket'
    old_evidence = app.state.rag.retrieve(actors['alice']['id'], query)
    old_chunk = old_evidence[0]
    replacement = store.ingest('projector', 'Replacement manual', 'Projector repair service ticket replacement instructions. ' * 35)
    with store.db.connect() as conn:
        migrations = [dict(row) for row in store.db.run(conn, 'SELECT * FROM schema_migrations ORDER BY version').fetchall()]
        counts = {table: store.db.run(conn, 'SELECT count(*) AS n FROM ' + table).fetchone()['n']
                  for table in ['document_chunks', 'chunk_embeddings']}
        if store.db.postgres:
            conn.execute("""CREATE FUNCTION xf01_publish_guard() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN IF NEW.status='ready' THEN RAISE EXCEPTION 'synthetic publication failure'; END IF; RETURN NEW; END; $$""")
            conn.execute('CREATE TRIGGER xf01_publish_guard BEFORE UPDATE ON index_jobs FOR EACH ROW EXECUTE FUNCTION xf01_publish_guard()')
        else:
            conn.execute("""CREATE TRIGGER xf01_publish_guard BEFORE UPDATE OF status ON index_jobs
                WHEN NEW.status='ready' BEGIN SELECT RAISE(ABORT,'synthetic publication failure'); END""")
    try:
        assert run_once(store, HashEmbedder())['outcome'] == 'retry_or_failed'
        assert store.job(replacement['id'])['indexed_chunks'] == 0
        assert store.document(public['document_id'])['indexes'][0]['ready_version_id'] == public['version_id']
        assert app.state.rag.retrieve(actors['alice']['id'], query) == old_evidence
        assert client.get('/rag/chunks/' + old_chunk['id'], headers=actors['alice']['headers'],
                          params={'space_id': public['space_id']}).status_code == 200
        assert client.get('/rag/chunks/' + old_chunk['id'], headers=actors['bob']['headers'],
                          params={'space_id': public['space_id']}).status_code == 404
        store.db.initialize()
        with store.db.connect() as conn:
            assert [dict(row) for row in store.db.run(conn, 'SELECT * FROM schema_migrations ORDER BY version').fetchall()] == migrations
            for table, n in counts.items():
                assert store.db.run(conn, 'SELECT count(*) AS n FROM ' + table).fetchone()['n'] == n
    finally:
        with store.db.connect() as conn:
            if store.db.postgres:
                conn.execute('DROP TRIGGER xf01_publish_guard ON index_jobs')
                conn.execute('DROP FUNCTION xf01_publish_guard()')
            else:
                conn.execute('DROP TRIGGER xf01_publish_guard')
    retry_at = store.job(replacement['id'])['available_at']
    store.clock = lambda: retry_at + 1
    assert run_once(store, HashEmbedder())['outcome'] == 'ready'
    new_evidence = app.state.rag.retrieve(actors['alice']['id'], query)
    assert new_evidence and {row['version_id'] for row in new_evidence} == {replacement['version_id']}
    assert client.get('/rag/chunks/' + old_chunk['id'], headers=actors['alice']['headers'],
                      params={'space_id': public['space_id']}).status_code == 404
    assert client.get('/rag/chunks/' + new_evidence[0]['id'], headers=actors['bob']['headers'],
                      params={'space_id': public['space_id']}).status_code == 404
