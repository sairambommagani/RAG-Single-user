"""
config.py

Single source of truth for every model name, dimension, and tunable
parameter in the pipeline. Nothing below this layer should hardcode a
model name or a magic number — import it from here instead, so a change
only ever needs to happen in one place.
"""

import os
from dotenv import load_dotenv

load_dotenv()


# --- Models -----------------------------------------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"          # 384-dim, fast, local
LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # small enough for free-tier GPU
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBED_DIM = 384

# --- Chunking (BPE-based, token count not character count) ------------
CHUNK_SIZE_TOKENS = 90     # target chunk size, in BPE tokens (LLM tokenizer)
CHUNK_OVERLAP_TOKENS = 15  # overlap between consecutive chunks, in tokens

# --- Retrieval / reranking ----------------------------------------------
DEFAULT_TOP_K = 8          # chunks retrieved per query variation, before rerank
CHUNK_RERANK_TOP_N = 3     # chunks kept per variation, after rerank
RRF_K = 60                 # standard damping constant for Reciprocal Rank Fusion
NUM_QUERY_VARIATIONS = 5

# Below this, a generated answer is not eligible to be selected as "best"
# even if it scores as the most relevant-sounding candidate. See
# answer_selection.py for why this exists.
FAITHFULNESS_THRESHOLD = 0.6

# --- Pinecone -----------------------------------------------------------
SHARED_NAMESPACE = "shared"
PINECONE_INDEX_NAME = "rag-multiuser-demo"
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")

# --- Paths ----------------------------------------------------------------
CORPUS_PATH = os.path.join(os.path.dirname(__file__), "data", "corpus.txt")
