"""
multiquery.py

Generates N semantically-equivalent rewordings of the user's question.
Parsing is regex-based so it survives markdown bullets, mixed numbering
styles, and conversational preamble ("Here are 5 questions:") that
smaller LLMs sometimes add despite instructions.
"""

import re

from config import NUM_QUERY_VARIATIONS
from generation import _run_llm

_LIST_PREFIX_RE = re.compile(r"^\s*(\d+[\.\)]|[-*•])\s*")


def _clean_line(line: str) -> str:
    """Strips numbering (1. / 1)) and markdown bullets (- / * / •) from
    the start of a line, regardless of which style the LLM used."""
    return _LIST_PREFIX_RE.sub("", line).strip()


def generate_query_variations(question: str, n: int = NUM_QUERY_VARIATIONS,
                               max_attempts: int = 3) -> list[str]:
    """Generates n semantically similar, UNIQUE questions. Any line
    without a '?' is filtered out as conversational noise rather than
    breaking the parse."""
    unique_questions: dict[str, str] = {}

    for _ in range(max_attempts):
        still_needed = n - len(unique_questions)
        if still_needed <= 0:
            break

        prompt = f"""Generate exactly {still_needed} semantically similar questions for the question below.
Every question must be phrased DIFFERENTLY from one another — no repeats or near-duplicates.

Original question: {question}

Rules:
- All {still_needed} questions must have the same meaning as the original.
- Each must be a complete question, worded differently from the others.
- Do not answer them.
- Number them from 1 to {still_needed}."""

        raw = _run_llm(prompt, max_new_tokens=200)
        lines = [l for l in raw.split("\n") if l.strip()]

        for line in lines:
            cleaned = _clean_line(line)
            if not cleaned or "?" not in cleaned:
                continue
            key = cleaned.lower().rstrip("?").strip()
            if key and key not in unique_questions:
                unique_questions[key] = cleaned

    return list(unique_questions.values())[:n]
