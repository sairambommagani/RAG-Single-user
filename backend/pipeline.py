"""
pipeline.py

Orchestrates the full flow. This file should stay thin — it wires
together the other modules in order, it doesn't contain business logic
itself. If something is wrong with retrieval, ranking, or generation,
the bug lives in that module's file, not here.

Flow:
  1 question -> N reworded variations (multiquery.py)
             -> parallel retrieval per variation (retrieval.py)
             -> per-variation chunk reranking (reranking.py)
             -> per-variation answer generation + faithfulness (generation.py)
             -> answer relevance scoring (reranking.py)
             -> faithfulness-gated best-answer selection (answer_selection.py)
"""

from multiquery import generate_query_variations
from retrieval import retrieve_parallel
from reranking import rerank_chunks, score_answer_relevance
from generation import generate_answer, estimate_faithfulness, REFUSAL_TEXT
from answer_selection import select_best_answer, rank_all_for_display
from ingestion import ingest_shared_document


def full_pipeline(index, question: str, user_id: str, top_k_per_query: int = 5) -> dict:
    variations = generate_query_variations(question)
    retrieved_lists = retrieve_parallel(index, variations, user_id, top_k_per_query)

    qa_pairs = []
    for q, retrieved in zip(variations, retrieved_lists):
        if not retrieved:
            qa_pairs.append({
                "question": q,
                "answer": REFUSAL_TEXT,
                "context": [],
                "faithfulness": 1.0,  # honest refusal, same convention as estimate_faithfulness
            })
            continue

        reranked_chunks = rerank_chunks(q, retrieved)
        context = [r["text"] for r in reranked_chunks]
        answer = generate_answer(q, context)
        faithfulness = estimate_faithfulness(answer, context)
        qa_pairs.append({
            "question": q,
            "answer": answer,
            "context": context,
            "faithfulness": round(faithfulness, 3),
        })

    score_answer_relevance(question, qa_pairs)  # adds 'relevance_score' to each pair
    best = select_best_answer(qa_pairs)

    return {
        "question": question,
        "qa_pairs": rank_all_for_display(qa_pairs),
        "best_answer": best["answer"],
    }


def handle_user_query(index, user_id: str, question: str, doc_filepath: str | None = None) -> dict:
    """Single entry point any caller uses. Ensures the shared document is
    ingested (idempotent — no-op after the first call, ever), then runs
    the full multi-query pipeline for this user's question."""
    if doc_filepath:
        ingest_shared_document(index, doc_filepath)
    else:
        ingest_shared_document(index)
    return full_pipeline(index, question, user_id)
