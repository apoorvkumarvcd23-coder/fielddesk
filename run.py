import uvicorn
from app import create_app
from settings import load_env

load_env()
import os
from embeddings import EmbeddingError, OllamaEmbedder
from generation import CascadingGenerator, OllamaGenerator

embedder = generator = None
if os.getenv('FIELDDESK_RAG') == 'ollama':
    try:
        embedder = OllamaEmbedder()
        generator = OllamaGenerator(os.getenv('FIELDDESK_GENERATION_MODEL', 'qwen3.5:9b'))
    except EmbeddingError:
        print('Local model setup unavailable: RAG will hand off. Check models and restart.')
    fast_model = os.getenv('FIELDDESK_FAST_GENERATION_MODEL')
    if generator and fast_model and fast_model != generator.model:
        try:
            generator = CascadingGenerator(OllamaGenerator(fast_model, extractive=True), generator,
                bypass_complex=os.getenv('FIELDDESK_BYPASS_COMPLEX') == '1')
        except EmbeddingError:
            print('Fast model unavailable: retaining the primary model.')
uvicorn.run(create_app(rag_embedder=embedder, rag_generator=generator), host='127.0.0.1', port=8101)
