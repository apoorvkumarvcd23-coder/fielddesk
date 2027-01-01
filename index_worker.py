"""Register an embedding space or process durable indexing jobs (local only)."""
import argparse
import json
import os
import time

from embeddings import EmbeddingError, HashEmbedder, OllamaEmbedder
from knowledge import KnowledgeStore, run_once
from settings import load_env
from storage import Database
from batch_index import run_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['register-space', 'once', 'run'])
    parser.add_argument('--backend', choices=['hash', 'ollama'], default='hash')
    parser.add_argument('--model', default='nomic-embed-text:v1.5')
    parser.add_argument('--lease-seconds', type=int, default=300, metavar='SECONDS',
                        help='Renewable 1–3600 second lease; each individual embedding batch must fit')
    parser.add_argument('--no-env', action='store_true', help='Use explicit process environment, ignoring local .env')
    parser.add_argument('--batch-jobs', type=int, default=1, choices=range(1, 33))
    args = parser.parse_args()
    if not 1 <= args.lease_seconds <= 3600:
        parser.error('--lease-seconds must be 1–3600')
    if not args.no_env:
        load_env()
    db = Database(os.getenv('DATABASE_URL', 'fielddesk.db'))
    db.initialize()
    store = KnowledgeStore(db)
    try:
        adapter = HashEmbedder() if args.backend == 'hash' else OllamaEmbedder(args.model)
    except EmbeddingError as failure:
        print(json.dumps({'status': 'unavailable', 'error': str(failure)}))
        return 1
    store.register_space(adapter.space)
    if args.command == 'register-space':
        print(json.dumps({'space_id': adapter.space.id, 'model': adapter.space.model,
                          'digest': adapter.space.digest, 'dimensions': adapter.space.dimensions}))
        return 0
    try:
        while True:
            if args.batch_jobs == 1:
                result = run_once(store, adapter, lease_seconds=args.lease_seconds)
                results = [result] if result else []
            else:
                results = run_batch(store, adapter, args.lease_seconds, args.batch_jobs)
            for item in results:
                print(json.dumps(item), flush=True)
            if args.command == 'once':
                return int(any(r['outcome'] != 'ready' for r in results))
            if not results:
                time.sleep(1)
    except KeyboardInterrupt:
        return 0  # Interrupted jobs remain leased and are reclaimed after expiry.


if __name__ == '__main__':
    raise SystemExit(main())
