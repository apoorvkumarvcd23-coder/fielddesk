"""Same-corpus retrieval diagnostic; isolated databases, no generation or tuning."""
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

from demo_indexing import disposable_postgres
from embeddings import EmbeddingError, HashEmbedder, OllamaEmbedder
from evaluate_retrieval import evaluate
from knowledge import KnowledgeStore, run_once
from rag import RagService, add_identity, set_grant
from storage import Database

ROOT = Path(__file__).resolve().parent
THRESHOLD = 0.35


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def compare(documents, cases, candidate, postgres=False):
    if not 1 <= len(documents) <= 32 or not 1 <= len(cases) <= 100:
        raise ValueError('Use 1–32 documents and 1–100 labelled cases')
    # Preserve the exact original chat diagnostic and its label validation.
    original = evaluate(documents, cases)
    adapters = {'hash': HashEmbedder(), 'candidate': candidate}
    if candidate.space.id == HashEmbedder.space.id:
        raise ValueError('Comparison requires distinct embedding spaces')
    with TemporaryDirectory(prefix='fielddesk-comparison-') as directory:
        database = disposable_postgres() if postgres else nullcontext(str(Path(directory)/'comparison.db'))
        with database as url:
            db = Database(url)
            db.initialize()
            store = KnowledgeStore(db)
            actor = add_identity(db, 'comparison-reader', 'user', secrets.token_urlsafe(32))
            restricted_actor = add_identity(db, 'comparison-restricted', 'user', secrets.token_urlsafe(32))
            for adapter in adapters.values(): store.register_space(adapter.space)
            jobs = []
            for number, document in enumerate(documents):
                for adapter in adapters.values():
                    job = store.ingest('comparison-'+str(number), document['title'], document['body'], adapter.space.id)
                    set_grant(db, job['document_id'], actor, True)
                    jobs.append(job)
            restricted = []
            for adapter in adapters.values():
                job = store.ingest('comparison-restricted', 'Restricted synthetic canary',
                                   'VIOLET-927 projector repair internal-only synthetic marker.', adapter.space.id)
                set_grant(db, job['document_id'], restricted_actor, True)
                restricted.append(job['document_id'])
                jobs.append(job)
            for adapter in adapters.values():
                while result := run_once(store, adapter):
                    if result['outcome'] != 'ready': raise RuntimeError('Comparison indexing did not complete')
            versions = sorted({job['version_id'] for job in jobs})
            reports = {}
            for name, adapter in adapters.items():
                service = RagService(db, adapter, threshold=-1.0)
                rows = []
                for case in cases:
                    started = time.perf_counter()
                    ranked = service.retrieve(actor, case['query'])
                    elapsed = (time.perf_counter()-started)*1000
                    if any(item['document_id'] in restricted for item in ranked):
                        raise RuntimeError('Restricted evidence entered comparison results')
                    evidence = [item for item in ranked if item['score'] >= THRESHOLD]
                    titles = [item['title'] for item in evidence]
                    ranked_titles = [item['title'] for item in ranked]
                    expected = case['expected_title']
                    rows.append({'id':case['id'], 'expected_title':expected, 'titles':titles,
                                 'ranked_titles_before_threshold':ranked_titles,
                                 'unthresholded_top1':bool(ranked_titles and ranked_titles[0]==expected) if expected else None,
                                 'unthresholded_hit_at_3':expected in ranked_titles if expected else None,
                                 'scores':[round(item['score'],8) for item in evidence],
                                 'top1_correct':bool(titles and titles[0]==expected) if expected else None,
                                 'hit_at_3':expected in titles if expected else None,
                                 'no_candidates':not titles, 'elapsed_ms':round(elapsed,3)})
                answerable = [row for row in rows if row['expected_title'] is not None]
                unsupported = [row for row in rows if row['expected_title'] is None]
                def metric(correct, total): return {'correct':correct,'total':total,'rate':correct/total if total else None}
                timings = sorted(row['elapsed_ms'] for row in rows)
                reports[name] = {
                    'space':{'id':adapter.space.id,**asdict(adapter.space)},
                    'metrics':{'unthresholded_top1':metric(sum(row['unthresholded_top1'] for row in answerable),len(answerable)),
                               'unthresholded_hit_at_3':metric(sum(row['unthresholded_hit_at_3'] for row in answerable),len(answerable)),
                               'runtime_top1':metric(sum(row['top1_correct'] for row in answerable),len(answerable)),
                               'runtime_hit_at_3':metric(sum(row['hit_at_3'] for row in answerable),len(answerable)),
                               'unsupported_no_candidates':metric(sum(row['no_candidates'] for row in unsupported),len(unsupported))},
                    'single_run_timing_ms':{'p50_nearest_rank':timings[math.ceil(len(timings)*.5)-1],
                                            'p95_nearest_rank':timings[math.ceil(len(timings)*.95)-1]},
                    'results':rows,
                }
            with db.connect() as conn:
                inventory = [dict(row) for row in db.run(conn,'''SELECT space_id,dimensions,count(*) AS vectors
                    FROM chunk_embeddings GROUP BY space_id,dimensions ORDER BY space_id''').fetchall()]
                targets = [dict(row) for row in db.run(conn,'''SELECT space_id,document_id,desired_version_id,ready_version_id
                    FROM index_targets ORDER BY space_id,document_id''').fetchall()]
            if len(inventory)!=2 or any(row['desired_version_id']!=row['ready_version_id'] for row in targets):
                raise RuntimeError('Comparison space inventory did not reconcile')
            for row in inventory:
                adapter = next(value for value in adapters.values() if value.space.id==row['space_id'])
                if row['dimensions']!=adapter.space.dimensions: raise RuntimeError('Mixed dimensions')
    return {
        'status':'passed','evaluation_kind':'retrieval-only development diagnostic, not a release-quality pass',
        'recorded_at_utc':datetime.now(timezone.utc).isoformat(),'platform':platform.system(),
        'storage':'PostgreSQL/pgvector' if postgres else 'disposable SQLite exact cosine scan',
        'documents':len(documents),'queries':len(cases),'restricted_indexed_documents':1,
        'corpus_sha256':fingerprint(documents),'cases_sha256':fingerprint(cases),
        'shared_version_ids':versions,'space_inventory':inventory,'ready_targets':targets,
        'runtime_threshold':THRESHOLD,'ranking_threshold':-1.0,'top_k':3,'query_order':[case['id'] for case in cases],
        'adapter_order':['hash','candidate'],'restricted_document_excluded':True,
        'original_offline_chat_diagnostic':original,'shared_versioned_retrieval':reports,
        'limits':('Same permitted body chunks and queries in both versioned spaces; original legacy chat diagnostic stays separate. '
                  'No generation, answer-support, citation-quality or handoff judgement. No threshold tuning or held-out cases. '
                  'Cosine scales differ by model; unsupported_no_candidates is not an answer-routing score. '
                  'One run, hash then candidate, with model/setup effects; timings are not a fair performance benchmark.'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',default='nomic-embed-text:v1.5')
    parser.add_argument('--expected-digest')
    parser.add_argument('--expected-dimensions',type=int)
    parser.add_argument('--postgres',action='store_true',help='Create and stop an owned disposable pgvector container')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    try:
        adapter = OllamaEmbedder(args.model, expected_digest=args.expected_digest, expected_dimensions=args.expected_dimensions)
        documents = json.loads((ROOT/'fixtures/manuals.json').read_text(encoding='utf-8'))
        cases = json.loads((ROOT/'fixtures/retrieval_cases.json').read_text(encoding='utf-8'))
        report = compare(documents,cases,adapter,args.postgres)
    except (EmbeddingError,ValueError) as error:
        print(json.dumps({'status':'unavailable','error':str(error)}))
        return 1
    report['execution'] = 'Actual local Ollama embeddings; no model adapter mocks'
    report['requested_pins'] = {'model':args.model,'digest':args.expected_digest,'dimensions':args.expected_dimensions}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'storage':report['storage'],'spaces':{name:value['space'] for name,value in report['shared_versioned_retrieval'].items()},
                      'metrics':{name:value['metrics'] for name,value in report['shared_versioned_retrieval'].items()}},indent=2))
    return 0


if __name__ == '__main__': raise SystemExit(main())
