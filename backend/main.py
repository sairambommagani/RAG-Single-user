"""
main.py

FastAPI entry point. Run with:
    uvicorn main:app --reload

The frontend (../frontend/) calls POST /query directly from the browser,
so CORS is enabled for local development.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import PINECONE_INDEX_NAME
from ingestion import get_or_create_index
from pipeline import handle_user_query
from models import preload_all

app = FastAPI(title="Multi-User RAG API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local dev only — restrict this before any real deployment
    allow_methods=["*"],
    allow_headers=["*"],
)

_index = None


@app.on_event("startup")
def on_startup():
    global _index
    preload_all()  # load models once at boot, not on the first request
    _index = get_or_create_index(PINECONE_INDEX_NAME)


def get_index():
    if _index is None:
        raise HTTPException(status_code=503, detail="Index not initialized yet")
    return _index


class QueryRequest(BaseModel):
    user_id: str = Field(..., min_length=1, description="Unique ID for the requesting user")
    question: str = Field(..., min_length=3, description="The user's question")


class QAPair(BaseModel):
    question: str
    answer: str
    faithfulness: float
    relevance_score: float


class QueryResponse(BaseModel):
    question: str
    qa_pairs: list[dict]
    best_answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    try:
        index = get_index()
        result = handle_user_query(index, request.user_id, request.question)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
