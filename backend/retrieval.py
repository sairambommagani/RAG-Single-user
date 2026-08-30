"""
retrieval.py

Multi-tenant retrieval from the shared Pinecone namespace, parallelized
across query variations, with Reciprocal Rank Fusion (RRF) to merge them.
"""

import concurrent.futures

from config import SHARED_NAMESPACE, DEFAULT_TOP_K, RRF_K
from ingestion import embed_text


def retrieve_shared(index, query: str, user_id: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """Retrieves from the single shared namespace, filtered so a user only
    ever sees chunks that are public OR explicitly allow-listed for them.
    This is the multi-tenancy access-control mechanism — no vector
    duplication per user required."""
    query_vec = embed_text(query)
    results = index.query(
        vector=query_vec,
        top_k=top_k,
        include_metadata=True,
        namespace=SHARED_NAMESPACE,
        filter={
            "$or": [
                {"is_public": True},
                {"allowed_users": {"$in": [user_id]}},
            ]
        },
    )
    return [{"text": m["metadata"]["text"], "score": m["score"]} for m in results["matches"]]


def retrieve_parallel(index, queries: list[str], user_id: str,
                       top_k_per_query: int = DEFAULT_TOP_K) -> list[list[dict]]:
    """Runs retrieval for all query variations CONCURRENTLY — each call is
    I/O-bound (network call to Pinecone), so threads give a real wall-clock
    speedup proportional to query count."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(queries)) as executor:
        futures = [
            executor.submit(retrieve_shared, index, q, user_id, top_k_per_query)
            for q in queries
        ]
        return [f.result() for f in futures]


def reciprocal_rank_fusion(ranked_lists: list[list[dict]], k: int = RRF_K) -> list[dict]:
    """Merges multiple ranked retrieval lists (one per query variation)
    into a single ranked list: score(doc) = sum(1 / (k + rank)) across
    every list the doc appears in. A chunk retrieved by MULTIPLE query
    variations floats to the top — a stronger relevance signal than any
    single query's raw similarity score alone."""
    rrf_scores: dict[str, float] = {}
    chunk_lookup: dict[str, dict] = {}

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list):
            text = item["text"]
            rrf_scores[text] = rrf_scores.get(text, 0.0) + 1.0 / (k + rank + 1)
            chunk_lookup[text] = item

    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [{**chunk_lookup[text], "rrf_score": score} for text, score in fused]
