# Multi-User RAG Pipeline — Space Exploration

Restructured from a single Colab notebook into a real backend/frontend
project, following review feedback.

## Project layout

```
rag-project/
├── backend/
│   ├── config.py            # every model name/parameter, one place
│   ├── models.py            # lazy-loaded singletons (HF pipeline() for the LLM)
│   ├── ingestion.py         # BPE token-based chunking + Pinecone ingestion
│   ├── retrieval.py         # multi-tenant retrieval, parallel + RRF fusion
│   ├── reranking.py         # cross-encoder reranking (chunks AND answers)
│   ├── generation.py        # closed-book prompting + faithfulness scoring
│   ├── multiquery.py        # 5 reworded question variations
│   ├── answer_selection.py  # faithfulness-gated best-answer selection
│   ├── pipeline.py          # thin orchestrator wiring the above together
│   ├── main.py              # FastAPI app (POST /query, GET /health)
│   ├── data/corpus.txt
│   ├── tests/test_pipeline.py   # pytest: answer quality + regression test
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js                   # calls the backend directly from the browser
└── README.md
```

Each backend file has one responsibility. If something's wrong with
retrieval, the bug is in `retrieval.py` — not buried inside a 400-line
notebook cell.

## What changed from the notebook version

| Feedback | What was done |
|---|---|
| Move off Colab | Full local project, run from VS Code |
| Ad-hoc `pip install` per cell | `requirements.txt` + standard virtual env; LLM loading also moved to Hugging Face's `pipeline()` API instead of manual `AutoModel` calls |
| Character-based chunking | Chunking now splits by BPE token count (using the LLM's own tokenizer), not raw character count — see `app/ingestion.py::bpe_chunk_text` |
| One flat notebook | Separate `backend/` and `frontend/` folders, each module single-purpose |
| No real UI | `frontend/` is a working page that calls the FastAPI backend live and shows every candidate answer with its faithfulness/relevance scores |

## Setup

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then fill in PINECONE_API_KEY
uvicorn main:app --reload
```

Server runs at `http://localhost:8000`. Check `http://localhost:8000/health`.

### Frontend

No build step — just open `frontend/index.html` directly in a browser
(or serve it with any static server), with the backend running.

### Tests

```bash
cd backend
pytest tests/ -v
```

Includes a regression test (`test_selection_prefers_faithful_refusal_over_hallucination`)
for the answer-selection bug found during development — see below.

## Design decisions

- **Embedding model:** `all-MiniLM-L6-v2` — small, fast, local, no API cost.
- **LLM:** `Qwen2.5-0.5B-Instruct`, loaded via `transformers.pipeline()`.
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Chunking:** BPE token windows (90 tokens, 15-token overlap) using the
  LLM's own tokenizer — chunk boundaries respect subword units instead of
  raw character counts.
- **Multi-tenancy:** one shared Pinecone namespace, access controlled via
  `is_public` / `allowed_users` metadata filtering at query time — avoids
  duplicating vectors per user.

## A bug found during development (and why the architecture now prevents it)

The answer-selection step originally ranked the 5 candidate answers by
**relevance to the question only** (a cross-encoder score), and never
checked the **faithfulness** score already being computed for each answer.
A fluent-sounding hallucination could — and did — outrank an honest
"I don't have enough information to answer that," because a cross-encoder
has no concept of whether an answer is actually grounded in its context.

The fix lives entirely in `answer_selection.py`: candidates are
filtered to those meeting a faithfulness threshold *before* being ranked
by relevance. `tests/test_pipeline.py` includes a regression test for
this exact case using a question the corpus doesn't meaningfully cover.

## Known limitations / next steps

- `estimate_faithfulness()` is a cosine-similarity proxy, not a full
  entailment-based faithfulness check (e.g. Ragas) — good enough to catch
  drift, not rigorous ground truth.
- No auth/rate-limiting on the API yet — needed before real deployment.
- Faithfulness threshold (0.6) is a reasonable default, not yet tuned
  against a larger labeled dataset.
