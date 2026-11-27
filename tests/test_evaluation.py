import pytest

from evaluate_retrieval import evaluate
from compare_retrieval import compare
from embeddings import HashEmbedder, Space


def test_evaluation_is_repeatable_and_does_not_use_configured_databases(tmp_path, monkeypatch):
    sentinel = tmp_path / 'user.db'
    sentinel.write_bytes(b'private database must remain untouched')
    monkeypatch.setenv('DATABASE_URL', str(sentinel))
    monkeypatch.setenv('TEST_DATABASE_URL', 'postgresql://unreachable/do-not-connect')
    documents = [{'title': 'Equipment', 'body': 'projector repair'}]
    cases = [
        {'id': 'answer', 'query': 'projector repair', 'expected_title': 'Equipment'},
        {'id': 'handoff', 'query': 'I need a human', 'expected_title': None},
    ]
    report = evaluate(documents, cases)
    assert report == evaluate(documents, cases)
    assert report['metrics']['top1_accuracy']['rate'] == 1
    assert report['metrics']['unanswerable_handoff']['rate'] == 1
    assert report['metrics']['grounded_citations'] == {'correct': 1, 'total': 1, 'rate': 1}
    assert sentinel.read_bytes() == b'private database must remain untouched'


def test_evaluation_surfaces_misses_and_rejects_invalid_labels():
    documents = [{'title': 'Equipment', 'body': 'projector repair'}]
    case = {'id': 'missing', 'query': '!!!', 'expected_title': 'Equipment'}
    report = evaluate(documents, [case])
    assert report['metrics']['top1_accuracy']['correct'] == 0
    assert report['results'][0]['routing_correct'] is False
    assert report['metrics']['grounded_citations']['rate'] is None
    with pytest.raises(ValueError, match='Expected title'):
        evaluate(documents, [{**case, 'expected_title': 'Unknown manual'}])
    with pytest.raises(ValueError, match='unique IDs'):
        evaluate(documents, [case, case])


def test_shared_comparison_preserves_original_labels_spaces_and_private_database(tmp_path, monkeypatch):
    class Fixture(HashEmbedder):
        # Same algorithm under a distinct test-only identity; not real learned inference.
        space=Space('test','comparison-fixture','synthetic-digest',256)
    sentinel=tmp_path/'user.db'
    sentinel.write_bytes(b'private database stays untouched')
    monkeypatch.setenv('DATABASE_URL',str(sentinel))
    monkeypatch.setenv('TEST_DATABASE_URL','postgresql://unreachable/do-not-connect')
    documents=[{'title':'Equipment','body':'projector repair'}]
    cases=[{'id':'answer','query':'projector repair','expected_title':'Equipment'},
           {'id':'unsupported','query':'!!!','expected_title':None}]
    report=compare(documents,cases,Fixture())
    second=compare(documents,cases,Fixture())
    assert report['original_offline_chat_diagnostic']==evaluate(documents,cases)
    assert report['shared_versioned_retrieval']['hash']['metrics']==report['shared_versioned_retrieval']['candidate']['metrics']
    assert report['shared_versioned_retrieval']['hash']['metrics']['unthresholded_top1']['correct']==1
    assert report['shared_version_ids']==second['shared_version_ids']
    assert report['corpus_sha256']==second['corpus_sha256'] and report['cases_sha256']==second['cases_sha256']
    assert {row['space_id'] for row in report['space_inventory']}=={HashEmbedder.space.id,Fixture.space.id}
    assert all(row['vectors']==2 for row in report['space_inventory'])
    assert report['restricted_document_excluded'] and report['query_order']==['answer','unsupported']
    assert sentinel.read_bytes()==b'private database stays untouched'


def test_shared_comparison_rejects_same_space_and_unknown_labels():
    documents=[{'title':'Equipment','body':'projector repair'}]
    cases=[{'id':'answer','query':'projector repair','expected_title':'Equipment'}]
    with pytest.raises(ValueError,match='distinct embedding spaces'):
        compare(documents,cases,HashEmbedder())
    with pytest.raises(ValueError,match='Expected title'):
        compare(documents,[{**cases[0],'expected_title':'unknown'}],HashEmbedder())
