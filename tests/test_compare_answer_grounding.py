import json

import pytest

from compare_answer_grounding import baseline
from embeddings import EmbeddingError


@pytest.mark.parametrize('output, valid', [
    ({'handoff': True, 'answer': ''}, True),
    ({'handoff': False, 'answer': 'An answer to grade.'}, True),
    ({'handoff': False, 'answer': ''}, False),
    ({'handoff': True, 'answer': 'Mixed outcome.'}, False),
])
def test_control_uses_the_same_model_with_no_corpus_and_retains_valid_outputs(output, valid):
    class Generator:
        model = 'synthetic-model'
        digest = 'digest'

        def _digest(self):
            return self.digest

        def _request(self, path, payload):
            assert path == '/api/generate' and payload['model'] == self.model
            assert payload['options'] == {'temperature': 0, 'seed': 7, 'num_ctx': 4096, 'num_predict': 400}
            assert 'SYNTHETIC QUESTION' in payload['prompt'] and 'chunk_id' not in payload['prompt']
            return {'done': True, 'response': json.dumps(output)}

    if valid:
        assert baseline(Generator(), 'SYNTHETIC QUESTION') == output
    else:
        with pytest.raises(EmbeddingError, match='invalid_generation'):
            baseline(Generator(), 'SYNTHETIC QUESTION')
