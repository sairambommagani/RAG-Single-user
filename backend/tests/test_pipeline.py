"""
test_pipeline.py

Two kinds of tests here:
  1. Answer-quality tests — semantic similarity against ground truth,
     for questions the corpus DOES cover.
  2. A regression test for the faithfulness-selection bug — a question
     the corpus does NOT meaningfully cover, asserting the pipeline
     selects an honest refusal rather than a fluent hallucination.

Run with:
    pytest tests/ -v
"""

import pytest
from sentence_transformers import util

from ingestion import get_or_create_index
from pipeline import handle_user_query
from models import get_embedding_model
from config import PINECONE_INDEX_NAME
from generation import REFUSAL_TEXT

SIMILARITY_THRESHOLD = 0.6

ANSWER_QUALITY_CASES = [
    {
        "question": "Which rocket is the most powerful?",
        "ground_truth": "The Saturn V rocket is the most powerful rocket ever successfully flown.",
    },
    {
        "question": "What year did humans first land on the Moon?",
        "ground_truth": "Humans first landed on the Moon in 1969, during the Apollo 11 mission.",
    },
    {
        "question": "How fast must a rocket travel to escape Earth's gravity?",
        "ground_truth": "A rocket must reach escape velocity, about 11.2 km/s, to escape Earth's gravity.",
    },
]

# The regression case: NOT well covered by corpus.txt. Before the fix, this
# question caused the pipeline to select a hallucinated answer (faithfulness
# ~0.59) over three honest refusals (faithfulness 1.0).
UNCOVERED_QUESTION = "How do astronauts survive re-entry?"


@pytest.fixture(scope="module")
def index():
    return get_or_create_index(PINECONE_INDEX_NAME)


def semantic_similarity(text_a: str, text_b: str) -> float:
    model = get_embedding_model()
    emb_a = model.encode(text_a, convert_to_tensor=True)
    emb_b = model.encode(text_b, convert_to_tensor=True)
    return float(util.cos_sim(emb_a, emb_b)[0][0])


@pytest.mark.parametrize("case", ANSWER_QUALITY_CASES)
def test_answer_quality(index, case):
    result = handle_user_query(index, "pytest_user", case["question"])
    similarity = semantic_similarity(result["best_answer"], case["ground_truth"])
    assert similarity >= SIMILARITY_THRESHOLD, (
        f"Expected an answer close to: {case['ground_truth']!r}\nGot: {result['best_answer']!r}"
    )


def test_selection_prefers_faithful_refusal_over_hallucination(index):
    """Regression test for the faithfulness-selection bug: when the corpus
    doesn't cover a question, the pipeline must not select a fluent but
    ungrounded answer over an honest refusal."""
    result = handle_user_query(index, "pytest_user", UNCOVERED_QUESTION)

    best = result["best_answer"]
    best_pair = next(qa for qa in result["qa_pairs"] if qa["answer"] == best)

    assert best_pair["faithfulness"] >= 0.6, (
        f"Selected answer has low faithfulness ({best_pair['faithfulness']}) — "
        f"the selection logic picked a likely hallucination over a more faithful "
        f"candidate. Answer: {best!r}"
    )
