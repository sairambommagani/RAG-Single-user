"""
generation.py

Answer generation (closed-book, context-only prompting via the HF
pipeline() API) and the faithfulness heuristic used to catch ungrounded
answers before they can be selected as "best" (see answer_selection.py).
"""

from sentence_transformers import util

from models import get_llm_pipeline, get_embedding_model

REFUSAL_TEXT = "I don't have enough information to answer that."
_REFUSAL_TEXT_LOWER = REFUSAL_TEXT.lower()


def _run_llm(prompt: str, max_new_tokens: int = 150) -> str:
    generator = get_llm_pipeline()
    messages = [{"role": "user", "content": prompt}]
    output = generator(
        messages,
        max_new_tokens=max_new_tokens,
        do_sample=False,  # greedy decoding — reduces invented embellishment
        return_full_text=False,
    )
    # HF text-generation pipeline with chat messages returns a list of
    # dicts with 'generated_text' holding the new assistant turn.
    return output[0]["generated_text"].strip()


def generate_answer(question: str, context_chunks: list[str]) -> str:
    context = "\n\n".join(context_chunks)
    prompt = f"""You are answering strictly based on the CONTEXT below. This is a
closed-book task: you must NOT use any outside knowledge, even if you know the
real-world answer. Only state facts that are explicitly written in the context.

CONTEXT:
{context}

QUESTION: {question}

Instructions:
- If the context contains the answer, answer using ONLY facts stated in the context.
- Do not add details, mechanisms, or examples that are not explicitly written above,
  even if they sound plausible or you believe they are true.
- If the context does NOT contain enough information to answer, respond exactly:
  "{REFUSAL_TEXT}"

ANSWER:"""
    return _run_llm(prompt)


def estimate_faithfulness(answer: str, context_chunks: list[str]) -> float:
    """Rough faithfulness signal: how semantically close is the answer to
    the context it was supposedly grounded in? Not a substitute for a real
    faithfulness evaluator (e.g. Ragas) — catches obvious semantic drift
    cheaply, but can't verify individual factual claims. An honest refusal
    is treated as fully faithful (1.0): declining is CORRECT behavior when
    context is insufficient, not a sign of drift."""
    if answer.strip().lower().startswith(_REFUSAL_TEXT_LOWER):
        return 1.0
    if not context_chunks:
        return 0.0
    model = get_embedding_model()
    answer_emb = model.encode(answer, convert_to_tensor=True)
    context_emb = model.encode(" ".join(context_chunks), convert_to_tensor=True)
    return float(util.cos_sim(answer_emb, context_emb)[0][0])
