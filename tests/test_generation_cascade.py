from types import SimpleNamespace

from embeddings import EmbeddingError
from generation import CascadingGenerator


def test_cascade_accepts_exactly_supported_answer_and_routes_other_responses():
    evidence = [{'id': 'allowed', 'text': 'Collect the signed permit at the service desk.'}]
    accepted = {'handoff': False, 'answer': 'at the service desk.',
                'citations': [{'chunk_id': 'allowed', 'quote': evidence[0]['text']}]}
    fallback = {'handoff': True, 'answer': '', 'citations': []}
    calls = []

    def primary(question, rows):
        calls.append((question, rows))
        return fallback, {'eval_count': 4}

    def route(response):
        def fast(_question, _rows):
            if isinstance(response, EmbeddingError):
                raise response
            return response, {'eval_count': 7}
        return CascadingGenerator(
            SimpleNamespace(model='fast', digest='fast-digest', generate=fast),
            SimpleNamespace(model='primary', digest='primary-digest', generate=primary),
        ).generate('Where is my permit?', evidence)

    output, metadata = route(accepted)
    assert output == accepted and metadata['generation_route'] == 'fast' and not calls
    invalid = {**accepted, 'citations': [{'chunk_id': 'not-in-prompt', 'quote': evidence[0]['text']}]}
    for rejection in [fallback, invalid, {**accepted, 'answer': 'from tomorrow onward'}]:
        output, metadata = route(rejection)
        assert output == fallback and metadata['generation_route'] == 'fallback'
        assert metadata['eval_count'] == 11
    output, metadata = route(EmbeddingError('model_busy'))
    assert output == fallback and metadata['eval_count'] == 4
    assert len(calls) == 4
