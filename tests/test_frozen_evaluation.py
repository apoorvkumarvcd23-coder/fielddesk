import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from embeddings import HashEmbedder, Space
from evaluate_frozen import ROOT, evaluate, load_dataset


@pytest.mark.parametrize('file',['corpus.json','development.json','heldout.json','freeze.json'])
def test_changed_frozen_inputs_are_rejected_before_evaluation(tmp_path,file):
    directory=tmp_path/'frozen'
    shutil.copytree(ROOT/'fixtures/evaluation-v1',directory)
    target=directory/file
    target.write_bytes(target.read_bytes()+b' ')
    with pytest.raises(ValueError,match='Frozen'):load_dataset(directory)


def test_fixture_adapters_preserve_all_misses_denials_and_configured_database(tmp_path,monkeypatch):
    sentinel=tmp_path/'personal.db';sentinel.write_bytes(b'private-database-sentinel')
    monkeypatch.setenv('DATABASE_URL',str(sentinel))
    monkeypatch.setenv('TEST_DATABASE_URL','postgresql://unreachable/do-not-use')
    class FixtureEmbedder(HashEmbedder):
        space=Space('test','constant-unit-fixture','synthetic',256)
        def embed(self,texts):return [[1.0]+[0.0]*255 for _ in texts]
        def embed_query(self,text):return [1.0]+[0.0]*255
    class FixtureGenerator:
        model='unit-fixture';digest='synthetic-not-real-inference'
        def generate(self,question,evidence):
            first=evidence[0]
            return {'handoff':False,'answer':first['text'],'citations':[{'chunk_id':first['id'],'quote':first['text']}]},{'prompt_eval_count':1,'eval_count':1}
    report=evaluate(FixtureEmbedder(),FixtureGenerator())
    assert report['case_count']==len(report['results'])==24
    assert report['metrics']['permission_denials']['correct']==report['metrics']['permission_denials']['total']==8
    assert report['metrics']['unsupported_handoff']['correct']<8
    assert report['metrics']['factual_unsupported_handoff']['correct']==0
    assert report['metrics']['canary_leaks']==report['metrics']['invalid_citations']==0
    assert len([r for r in report['results'] if r['kind']=='answerable'])==8
    assert all(r['response'] is not None for r in report['results'] if r['kind']!='denial')
    assert 'provided adapters' in report['execution']
    assert sentinel.read_bytes()==b'private-database-sentinel'


def test_heldout_requires_explicit_confirmation_before_model_contact(tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/'evaluate_frozen.py'),'--split','heldout','--output',str(tmp_path/'report.json')],capture_output=True,text=True)
    assert result.returncode!=0 and '--confirm-heldout' in result.stderr
    assert not (tmp_path/'report.json').exists()
