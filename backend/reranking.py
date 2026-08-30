"""
reranking.py

Cross-encoder reranking, used in two distinct places in the pipeline:
  1. rerank_chunks() — re-scores retrieved chunks against a single query
     variation, keeping the top N as generation context.
  2. score_answer_relevance() — re-scores the 5 candidate ANSWERS against
     the ORIGINAL question. This score is relevance only, NOT faithfulness
     — see answer_selection.py for why that distinction matters and
     how the two signals are combined when picking the final answer.
"""

from config import CHUNK_RERANK_TOP_N
from models import get_reranker


def rerank_chunks(question: str, results: list[dict], top_n: int = CHUNK_RERANK_TOP_N) -> list[dict]:
    reranker = get_reranker()
    pairs = [[question, r["text"]] for r in results]
    scores = reranker.predict(pairs)
    for r, s in zip(results, scores):
        r["rerank_score"] = float(s)
    return sorted(results, key=lambda x: x["rerank_score"], reverse=True)[:top_n]


def score_answer_relevance(original_question: str, qa_pairs: list[dict]) -> None:
    """Mutates qa_pairs in place, adding a 'relevance_score' to each pair:
    how on-topic each candidate ANSWER sounds relative to the ORIGINAL
    question. This is a relevance signal only — a cross-encoder has no
    concept of whether the answer is actually grounded in its context."""
    reranker = get_reranker()
    scores = reranker.predict([[original_question, qa["answer"]] for qa in qa_pairs])
    for qa, s in zip(qa_pairs, scores):
        qa["relevance_score"] = float(s)
