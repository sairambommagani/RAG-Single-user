"""
answer_selection.py

Picks the single "best answer" out of N independently generated
candidate answers.

WHY THIS IS ITS OWN FILE:
--------------------------
This is where a real bug lived: the original selection logic ranked
candidates by relevance_score alone (how on-topic an answer SOUNDS
relative to the original question, from the cross-encoder in
reranking.py) and never checked faithfulness (whether the answer
is actually GROUNDED in its retrieved context, from
generation.estimate_faithfulness).

A cross-encoder has no concept of truthfulness — a fluent, confident,
but ungrounded answer can score as more "relevant" than a short, honest
"I don't have enough information to answer that." That let a hallucinated
answer beat three correct refusals in testing (faithfulness 0.592 winning
over three answers at 1.000).

THE FIX: gate on faithfulness FIRST, then rank by relevance only among
answers that clear the bar. If nothing clears it, fall back to the full
set rather than returning nothing.
"""

from config import FAITHFULNESS_THRESHOLD


def select_best_answer(qa_pairs: list[dict]) -> dict:
    """qa_pairs: list of dicts, each already containing 'faithfulness'
    (from estimate_faithfulness) and 'relevance_score' (from
    score_answer_relevance). Returns the single best qa_pair dict."""
    faithful_pairs = [qa for qa in qa_pairs if qa["faithfulness"] >= FAITHFULNESS_THRESHOLD]
    candidates = faithful_pairs if faithful_pairs else qa_pairs
    return max(candidates, key=lambda x: x["relevance_score"])


def rank_all_for_display(qa_pairs: list[dict]) -> list[dict]:
    """Orders the full set of candidates for transparency/debugging:
    faithful answers first, then by relevance within each group — so
    WHY an answer won (or lost) is visible, not just the final pick."""
    return sorted(
        qa_pairs,
        key=lambda x: (x["faithfulness"] >= FAITHFULNESS_THRESHOLD, x["relevance_score"]),
        reverse=True,
    )
