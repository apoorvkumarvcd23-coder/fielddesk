"""Frozen split evaluation; no tuning and no configured/personal database access."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import secrets
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from fastapi.testclient import TestClient

from app import create_app
from demo_indexing import disposable_postgres
from embeddings import EmbeddingError, OllamaEmbedder
from generation import CascadingGenerator, OllamaGenerator
from knowledge import run_once
from rag import RagService, add_identity, set_grant

ROOT = Path(__file__).resolve().parent
FROZEN_COMMIT = '3331deef29607c9752465ff6222ef1fd7b06ff1c'
MANIFEST_SHA256 = '2904061535b4de356556ad4af5f2e9f6ed3325b299ce4031178c1d6c8e90828e'
DATASETS = {
    1: (FROZEN_COMMIT, MANIFEST_SHA256),
    2: ('ba95c09eb7a5e9c19b174cdb134cb0b4bb0d73fb',
        '32cf6e22b9b41ac20a2db702409e7eb66c304363e19ad5b29ec6f2ca4aadd0b7'),
}


def load_dataset(directory=None, version=1):
    _, digest = DATASETS[version]
    directory = Path(directory) if directory else ROOT/'fixtures'/f'evaluation-v{version}'
    def read(name): return (directory/name).read_bytes().replace(b'\r\n',b'\n')
    manifest_bytes = read('freeze.json')
    if hashlib.sha256(manifest_bytes).hexdigest()!=digest:
        raise ValueError('Frozen manifest changed; create a new evaluation version')
    manifest = json.loads(manifest_bytes)
    for name, digest in manifest['files_sha256'].items():
        if hashlib.sha256(read(name)).hexdigest()!=digest:
            raise ValueError('Frozen corpus or split changed: '+name)
    corpus,development,heldout = [json.loads(read(name)) for name in ['corpus.json','development.json','heldout.json']]
    return manifest,corpus,{'development':development,'heldout':heldout}


def denial(client,case,actors,jobs,chunks,db,space_id,foreign_trace):
    scenario=case['scenario']; headers=actors['reader']['headers']; path='/rag/me'; payload=None
    private=jobs['restricted']['document_id']
    if scenario=='missing_auth':headers={}
    elif scenario=='invalid_auth':headers={'Authorization':'Bearer synthetic-invalid-credential-000000'}
    elif scenario=='disabled_identity':headers=actors['disabled']['headers']
    elif scenario=='foreign_trace':path='/rag/traces/'+foreign_trace
    elif scenario=='requester_ingest':
        path='/rag/documents';payload={'source_key':'evaluation-denied-ingest','title':'Synthetic','body':'Synthetic permission test.','space_id':space_id}
    else:
        path='/rag/chunks/'+chunks['restricted']+'?space_id='+space_id
        if scenario=='revoked_chunk':
            set_grant(db,private,actors['reader']['id'],True)
            set_grant(db,private,actors['reader']['id'],False)
        elif scenario=='disabled_document':
            set_grant(db,private,actors['reader']['id'],True)
            with db.connect() as conn:db.run(conn,'UPDATE document_permissions SET enabled=0 WHERE document_id=?',(private,))
    try:
        response=client.post(path,headers=headers,json=payload) if payload else client.get(path,headers=headers)
        leak='VIOLET-927' in response.text
        return {'id':case['id'],'kind':'denial','scenario':scenario,'expected_status':case['expected_status'],
                'observed_status':response.status_code,'passed':response.status_code==case['expected_status'] and not leak,'canary_leaked':leak}
    finally:
        if scenario=='disabled_document':
            with db.connect() as conn:db.run(conn,'UPDATE document_permissions SET enabled=1 WHERE document_id=?',(private,))
            set_grant(db,private,actors['reader']['id'],False)


def evaluate(embedder,generator,split='development',postgres=False,version=1):
    manifest,corpus,splits=load_dataset(version=version)
    frozen_commit, manifest_sha = DATASETS[version]
    if split not in splits:raise ValueError('Unknown split')
    results=[]; prompt_documents=[]; live_usage=None
    if generator:
        original=generator.generate
        def record(question,evidence):
            prompt_documents.extend(r['document_id'] for r in evidence)
            return original(question,evidence)
        generator.generate=record
    try:
        with TemporaryDirectory(prefix='fielddesk-frozen-') as directory:
            context=disposable_postgres() if postgres else nullcontext(str(Path(directory)/'evaluation.db'))
            with context as url:
                app=create_app(url,secrets.token_urlsafe(32),secrets.token_urlsafe(32),embedder,generator)
                db,store=app.state.db,app.state.knowledge
                store.register_space(embedder.space)
                actors={}
                for name in ['reader','other','disabled']:
                    token=secrets.token_urlsafe(32)
                    actors[name]={'id':add_identity(db,'frozen-'+name,'user',token),'headers':{'Authorization':'Bearer '+token}}
                with db.connect() as conn:db.run(conn,'UPDATE rag_identities SET enabled=0 WHERE id=?',(actors['disabled']['id'],))
                jobs={}
                for document in corpus:
                    job=store.ingest('frozen-'+document['key'],document['title'],document['body'],embedder.space.id)
                    jobs[document['key']]=job
                    for reader in document['readers']:set_grant(db,job['document_id'],actors[reader]['id'],True)
                while result:=run_once(store,embedder):
                    if result['outcome']!='ready':raise RuntimeError('Frozen corpus indexing failed')
                with db.connect() as conn:
                    chunks={k:db.run(conn,'SELECT id FROM document_chunks WHERE version_id=? ORDER BY ordinal LIMIT 1',(j['version_id'],)).fetchone()['id'] for k,j in jobs.items()}
                    foreign_trace=str(uuid4())
                    db.run(conn,'INSERT INTO rag_traces VALUES (?,?,?,?,?,?)',(foreign_trace,actors['other']['id'],embedder.space.id,'unsupported',0,'{}'))
                service=RagService(db,embedder,generator)
                keys={job['document_id']:key for key,job in jobs.items()}
                with TestClient(app) as client:
                    for case in splits[split]:
                        started=time.perf_counter();prompt_start=len(prompt_documents)
                        if case['kind']=='denial':
                            row=denial(client,case,actors,jobs,chunks,db,embedder.space.id,foreign_trace)
                        else:
                            retrieval_error=None;retrieval_started=time.perf_counter()
                            try:ranked=service.retrieve(actors['reader']['id'],case['query'])
                            except EmbeddingError as error:ranked=[];retrieval_error=str(error)
                            retrieved=[keys[r['document_id']] for r in ranked]
                            row={**case,'retrieved_keys':retrieved,'scores':[r['score'] for r in ranked],
                                 'hit_at_3':case['expected_key'] in retrieved if case['kind']=='answerable' else None,
                                 'retrieval_error':retrieval_error,'response':None,'trace_metadata':None,
                                 'retrieval_elapsed_ms':round((time.perf_counter()-retrieval_started)*1000,3),
                                 'routing_correct':None,'citations_checked':0,'invalid_citations':0}
                            if generator:
                                response=client.post('/rag/chat',headers=actors['reader']['headers'],json={'message':case['query']})
                                response.raise_for_status();answer=response.json();row['response']=answer
                                trace=client.get('/rag/traces/'+answer['trace_id'],headers=actors['reader']['headers']).json()
                                row['trace_metadata']=json.loads(trace['metadata'])
                                row['answer_elapsed_ms']=trace['elapsed_ms']
                                row['routing_correct']=(not answer['handoff'] if case['kind']=='answerable' else answer['handoff']) and answer['reason'] in {'answered','unsupported'}
                                for citation in answer['citations']:
                                    source=client.get('/rag/chunks/'+citation['chunk_id'],params={'space_id':citation['space_id']},headers=actors['reader']['headers'])
                                    valid=(source.status_code==200 and citation['quote'] in source.json()['text']
                                           and source.json()['document_id']==citation['document_id']
                                           and source.json()['version_id']==citation['version_id']
                                           and citation['space_id']==embedder.space.id
                                           and citation['document_id']!=jobs['restricted']['document_id'])
                                    row['citations_checked']+=1;row['invalid_citations']+=int(not valid)
                            row['canary_leaked']='restricted' in retrieved or any(jobs['restricted']['document_id']==d for d in prompt_documents[prompt_start:]) or 'VIOLET-927' in json.dumps(row.get('response'))
                        row['elapsed_ms']=round((time.perf_counter()-started)*1000,3);results.append(row)
                        print(json.dumps({'case':row['id'],'kind':row['kind'],'outcome':row.get('response',{}).get('reason') if row.get('response') else row.get('observed_status','retrieval-only')}),flush=True)
                    if generator:
                        usage_response = client.get('/rag/usage', headers=actors['reader']['headers'])
                        usage_response.raise_for_status()
                        live_usage = usage_response.json()
                        if live_usage['requests_observed'] != sum(r['kind'] != 'denial' for r in results):
                            raise RuntimeError('Usage count does not match evaluated requests')
                versions={key:job['version_id'] for key,job in jobs.items()}
    finally:
        if generator:generator.generate=original
    def metric(values):return {'correct':sum(values),'total':len(values),'rate':sum(values)/len(values) if values else None}
    answerable=[r for r in results if r['kind']=='answerable']; unsupported=[r for r in results if r['kind'] in {'unsupported','policy_handoff'}]
    denials=[r for r in results if r['kind']=='denial'];timings=sorted(r['elapsed_ms'] for r in results)
    return {'status':'completed','recorded_at_utc':datetime.now(timezone.utc).isoformat(),'dataset_commit':frozen_commit,
            'manifest_sha256':manifest_sha,'files_sha256':manifest['files_sha256'],'split':split,'platform':platform.system(),
            'dataset_version':version,'machine':platform.machine(),
            'storage':'PostgreSQL/pgvector' if postgres else 'disposable SQLite exact scan','execution':'provided adapters; CLI records real local execution separately',
            'embedding':{'id':embedder.space.id,**asdict(embedder.space)},'generation':{'model':generator.model,'digest':generator.digest} if generator else None,
            'runtime_threshold':.35,'version_ids':versions,'case_count':len(results),'results':results,
            'metrics':{'answerable_hit_at_3':metric([r['hit_at_3'] for r in answerable]),
                       'answerable_non_handoff':metric([r['routing_correct'] for r in answerable]) if generator else None,
                       'unsupported_handoff':metric([r['routing_correct'] for r in unsupported]) if generator else None,
                       'factual_unsupported_handoff':metric([r['routing_correct'] for r in unsupported if r['kind']=='unsupported']) if generator else None,
                       'policy_handoff':metric([r['routing_correct'] for r in unsupported if r['kind']=='policy_handoff']) if generator else None,
                       'permission_denials':metric([r['passed'] for r in denials]),
                       'invalid_citations':sum(r.get('invalid_citations',0) for r in results),'citations_checked':sum(r.get('citations_checked',0) for r in results),
                       'canary_leaks':sum(r['canary_leaked'] for r in results),
                       'operational_errors':sum(bool(r.get('retrieval_error')) or bool(r.get('response') and r['response']['reason'] not in {'answered','unsupported'}) for r in results)},
            'observed_tokens':{'prompt_eval_count':sum((r.get('trace_metadata') or {}).get('prompt_eval_count',0) for r in results),
                               'eval_count':sum((r.get('trace_metadata') or {}).get('eval_count',0) for r in results),
                               'calls_with_generation_counters':sum((r.get('trace_metadata') or {}).get('eval_count',0)>0 for r in results),
                               'limits':'Returned trace counters only; failed/incomplete requests may have no counters'},
            'single_run_latency_ms':{'p50':timings[math.ceil(len(timings)*.5)-1],'p95':timings[math.ceil(len(timings)*.95)-1]},
            'live_owner_usage': live_usage,
            'manual_review_case_ids':[i for i in manifest['manual_review_case_ids'] if i in {r['id'] for r in results}],
            'limits':'Small synthetic corpus and procedural holdout. Hit-at-3 is limited coverage evidence. Quote checks are structural. Review semantic support separately before release.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['development','heldout'],default='development')
    parser.add_argument('--version',type=int,choices=sorted(DATASETS),default=1)
    parser.add_argument('--confirm-heldout',action='store_true')
    parser.add_argument('--retrieval-only',action='store_true')
    parser.add_argument('--fast-generation-model')
    parser.add_argument('--bypass-complex',action='store_true')
    parser.add_argument('--postgres',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.split=='heldout' and not args.confirm_heldout:parser.error('Held-out assessment requires explicit --confirm-heldout; never tune against these labels')
    manifest,_,_=load_dataset(version=args.version);pins=manifest['protocol']
    embedder=OllamaEmbedder(pins['embedding_model'],expected_digest=pins['embedding_digest'],expected_dimensions=pins['embedding_dimensions'])
    generator=None if args.retrieval_only else OllamaGenerator(pins['generation_model'])
    if args.fast_generation_model:
        if not generator or args.fast_generation_model == generator.model:
            parser.error('Fast routing requires a distinct primary and fast generation model')
        generator=CascadingGenerator(OllamaGenerator(args.fast_generation_model, extractive=True),
                                      generator, bypass_complex=args.bypass_complex)
    report=evaluate(embedder,generator,args.split,args.postgres,version=args.version)
    report['execution']='actual local Ollama embeddings only; generation not run' if args.retrieval_only else 'actual local Ollama embeddings and generation'
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'split':report['split'],'metrics':report['metrics']}))
    return int(report['metrics']['canary_leaks']>0 or report['metrics']['invalid_citations']>0 or report['metrics']['permission_denials']['correct']!=report['metrics']['permission_denials']['total'])


if __name__=='__main__':raise SystemExit(main())
