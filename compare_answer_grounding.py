"""Collect paired RAG and no-retrieval answers on the frozen development cases."""

import argparse
import json
from pathlib import Path

from embeddings import EmbeddingError
from evaluate_frozen import evaluate, load_dataset
from generation import OllamaGenerator, unique_json_object

BASELINE_PROMPT = (
    'Answer the internal service question concisely. If you do not know the answer, '
    'set handoff=true and answer="". Do not invent facts. Return only the required JSON.\n'
)
BASELINE_SCHEMA = {
    'type': 'object', 'additionalProperties': False, 'required': ['handoff', 'answer'],
    'properties': {'handoff': {'type': 'boolean'}, 'answer': {'type': 'string', 'maxLength': 1200}},
}


def baseline(generator, question):
    if generator._digest() != generator.digest:
        raise EmbeddingError('model_changed')
    result = generator._request('/api/generate', {
        'model': generator.model, 'prompt': BASELINE_PROMPT + json.dumps({'question': question}),
        'format': BASELINE_SCHEMA, 'stream': False, 'think': False, 'keep_alive': 0,
        'options': {'temperature': 0, 'seed': 7, 'num_ctx': 4096, 'num_predict': 400},
    })
    if generator._digest() != generator.digest:
        raise EmbeddingError('model_changed')
    if result.get('done') is not True or result.get('done_reason') == 'length':
        raise EmbeddingError('incomplete_generation')
    output = json.loads(result.get('response', ''), object_pairs_hook=unique_json_object)
    if (not isinstance(output, dict) or set(output) != {'handoff', 'answer'}
            or type(output['handoff']) is not bool or not isinstance(output['answer'], str)
            or len(output['answer']) > 1200 or output['handoff'] != (not output['answer'].strip())):
        raise EmbeddingError('invalid_generation')
    return output


def compare(postgres, report_path=None):
    manifest, _, splits = load_dataset()
    pins = manifest['protocol']
    generator = OllamaGenerator(pins['generation_model'])
    if report_path is None:
        from embeddings import OllamaEmbedder
        embedder = OllamaEmbedder(pins['embedding_model'], expected_digest=pins['embedding_digest'],
                                  expected_dimensions=pins['embedding_dimensions'])
        report = evaluate(embedder, generator, 'development', postgres)
    else:
        report = json.loads(report_path.read_text(encoding='utf-8'))
        expected = [(row['id'], row['kind'], row.get('query')) for row in splits['development']]
        observed = [(row['id'], row['kind'], row.get('query')) for row in report['results']]
        if (observed != expected or report['split'] != 'development'
                or report['files_sha256'] != manifest['files_sha256']
                or report['generation'] != {'model': generator.model, 'digest': generator.digest}
                or report['execution'] != 'actual local Ollama embeddings and generation'):
            raise ValueError('Expected an actual frozen-development report for the current model digest')
    pairs = []
    for row in report['results']:
        if row['kind'] not in {'answerable', 'unsupported'}:
            continue
        try:
            control, failure = baseline(generator, row['query']), None
        except (EmbeddingError, ValueError, TypeError, RecursionError) as error:
            control, failure = None, type(error).__name__
        pairs.append({
            'id': row['id'], 'kind': row['kind'], 'query': row['query'],
            'expected_fact': row.get('expected_fact'), 'expected_source': row['expected_key'],
            'rag': row['response'], 'no_retrieval': control, 'no_retrieval_error': failure,
        })
    return {
        'manifest_sha256': report['manifest_sha256'], 'generation': report['generation'],
        'embedding': report['embedding'], 'storage': report['storage'],
        'rag_structural_metrics': report['metrics'], 'pairs': pairs,
        'limits': 'Development diagnostic. Both arms use the same generation model and decoding '
                  'settings. The no-retrieval arm uses a separate prompt and grammar without '
                  'citations. This compares product behavior, not a single-factor ablation. '
                  'Semantic grading and coverage analysis are required for a quality percentage.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--postgres', action='store_true')
    parser.add_argument('--rag-report', type=Path, help='reuse an actual development report from this run')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.postgres, args.rag_report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f"Collected {len(result['pairs'])} paired cases. Grade the retained answers before reporting a gain.")


if __name__ == '__main__':
    main()
