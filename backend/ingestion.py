"""
ingestion.py

Handles turning raw corpus text into chunks, and chunks into embeddings
stored in Pinecone.

CHUNKING METHOD: BPE token-based, not character-based.
-------------------------------------------------------
The previous version used LangChain's RecursiveCharacterTextSplitter,
which cuts every N *characters* regardless of where token boundaries
actually fall — it's cheap, but it can slice a chunk mid-word or in a
way that doesn't line up with how the LLM actually reads the text.

Here, chunking is done directly against the LLM's own BPE tokenizer:
text is encoded into token ids, split into fixed-size token windows with
overlap, then each window is decoded back into text. This means chunk
boundaries respect the same subword units the model will actually see
at generation time — more accurate than a character-count heuristic,
and it removes the langchain-text-splitters dependency entirely.
"""

from config import CORPUS_PATH, CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS, SHARED_NAMESPACE
from models import get_llm_tokenizer, get_embedding_model, get_pinecone_client


def bpe_chunk_text(text: str, chunk_size: int = CHUNK_SIZE_TOKENS,
                    overlap: int = CHUNK_OVERLAP_TOKENS) -> list[str]:
    """Splits `text` into overlapping chunks using the LLM's BPE tokenizer,
    windowing by TOKEN count rather than character count."""
    tokenizer = get_llm_tokenizer()
    token_ids = tokenizer.encode(text)

    if not token_ids:
        return []

    chunks = []
    step = max(chunk_size - overlap, 1)  # guard against overlap >= chunk_size
    for start in range(0, len(token_ids), step):
        window = token_ids[start:start + chunk_size]
        if not window:
            break
        chunk_text = tokenizer.decode(window, skip_special_tokens=True).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if start + chunk_size >= len(token_ids):
            break
    return chunks


def load_and_chunk(filepath: str = CORPUS_PATH) -> list[str]:
    """Loads a plain-text file and splits it into BPE-token-based chunks."""
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    return bpe_chunk_text(text)


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    return model.encode(texts).tolist()


def embed_text(text: str) -> list[float]:
    model = get_embedding_model()
    return model.encode(text).tolist()


def is_shared_doc_ingested(index) -> bool:
    """Checks whether the shared document has already been ingested at
    all, regardless of which user is asking — ingested ONCE, ever."""
    stats = index.describe_index_stats()
    namespaces = stats.get("namespaces", {})
    return SHARED_NAMESPACE in namespaces and namespaces[SHARED_NAMESPACE].get("vector_count", 0) > 0


def ingest_shared_document(index, filepath: str = CORPUS_PATH,
                            allowed_users: list[str] | None = None) -> None:
    """Ingests a document ONCE into a shared namespace. Access control is
    handled via metadata + query-time filtering (see retrieval.py),
    not by duplicating vectors per user. `allowed_users=None` means public."""
    if is_shared_doc_ingested(index):
        print("[shared] document already ingested — skipping re-ingest")
        return

    chunks = load_and_chunk(filepath)
    vectors_emb = embed_texts(chunks)
    is_public = allowed_users is None

    vectors = [
        {
            "id": f"shared-chunk-{i}",
            "values": vec,
            "metadata": {
                "text": chunks[i],
                "is_public": is_public,
                "allowed_users": allowed_users or [],
            },
        }
        for i, vec in enumerate(vectors_emb)
    ]
    index.upsert(vectors=vectors, namespace=SHARED_NAMESPACE)
    print(f"[shared] ingested {len(vectors)} BPE-chunked passages from {filepath} (public={is_public})")


def get_or_create_index(index_name: str):
    from pinecone import ServerlessSpec
    from config import EMBED_DIM
    pc = get_pinecone_client()
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(index_name)
