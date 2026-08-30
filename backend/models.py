"""
models.py

Every heavyweight model is loaded exactly once and cached here, not
reloaded on every request. FastAPI's startup event calls preload_all()
once when the server boots, so the FIRST user request isn't the one
that pays the multi-second model-load cost.

The LLM is loaded through Hugging Face's high-level pipeline() API
rather than manually wiring AutoTokenizer + AutoModelForCausalLM.generate()
together — pipeline() is the standard interface for this, handles
tokenization/generation/decoding in one call, and is what most reviewers
expect to see for a straightforward text-generation use case like this one.
"""

from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline as hf_pipeline, AutoTokenizer
from pinecone import Pinecone

from config import EMBED_MODEL_NAME, LLM_MODEL_NAME, RERANKER_MODEL_NAME, PINECONE_API_KEY

_embedding_model: SentenceTransformer | None = None
_llm_pipeline = None
_llm_tokenizer = None  # kept separately: needed for BPE-based chunking too
_reranker: CrossEncoder | None = None
_pc_client: Pinecone | None = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embedding_model


def get_llm_tokenizer():
    """Exposed separately from the generation pipeline because the BPE
    chunker (ingestion.py) needs the tokenizer alone, without paying
    the cost of also loading generation machinery."""
    global _llm_tokenizer
    if _llm_tokenizer is None:
        _llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    return _llm_tokenizer


def get_llm_pipeline():
    global _llm_pipeline
    if _llm_pipeline is None:
        _llm_pipeline = hf_pipeline(
            task="text-generation",
            model=LLM_MODEL_NAME,
            tokenizer=get_llm_tokenizer(),
            torch_dtype="auto",
            model_kwargs={"low_cpu_mem_usage": True},
        )
    return _llm_pipeline


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker


def get_pinecone_client() -> Pinecone:
    global _pc_client
    if _pc_client is None:
        _pc_client = Pinecone(api_key=PINECONE_API_KEY)
    return _pc_client


def preload_all():
    """Called once at FastAPI startup so model-loading latency happens
    at server boot, not on the first user's request."""
    get_embedding_model()
    get_llm_pipeline()
    get_reranker()
