#API for RAG-from-Scratch to answer questions based on documents
import os
from pathlib import Path
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.loader import load_documents
from src.chunker import chunk_documents
from src.embedder import Embedder, load_or_create_vectors
from src.retriever import retrieve
from src.answerer import answer_question

ROOT = Path(__file__).resolve().parent

load_dotenv(ROOT / ".env")

app = FastAPI(
    title="RAG-from-Scratch API",
    description="Document-based question answering using RAG",
    version="1.0.0",
)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.30, ge=0.0, le=1.0)


@lru_cache(maxsize=1)
def get_rag_components():
    documents = load_documents(ROOT / "data")

    if len(documents) < 10:
        raise RuntimeError(
            f"Assignment requires 10+ documents; found {len(documents)}"
        )

    chunks = chunk_documents(documents, chunk_size=800, overlap=150)
    embedder = Embedder()
    vectors = load_or_create_vectors(
        chunks, ROOT / "vector_store", embedder
    )

    return chunks, embedder, vectors


@app.get("/")
def root():
    return {
        "message": "RAG API is running",
        "docs": "/docs",
    }


@app.post("/ask")
def ask(request: QuestionRequest):
    try:
        chunks, embedder, vectors = get_rag_components()

        query_vector = embedder.encode([request.question])[0]

        retrieved = retrieve(
            query_vector,
            chunks,
            vectors,
            request.top_k,
            request.min_score,
        )

        result = answer_question(request.question, retrieved)
        return result

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Question processing failed: {str(error)}",
        ) from error
