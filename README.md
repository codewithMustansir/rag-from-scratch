# RAG from Scratch

A Retrieval-Augmented Generation (RAG) system built from scratch in Python. It answers questions over a document collection using custom document loading, chunking, embedding, and vector retrieval. Answers are returned as structured JSON with source citations, and the system abstains when the available evidence is insufficient.

## Demo

**Video:** [Add your demo video link here](VIDEO_LINK_HERE)

The demo covers:
- Questions answered using retrieved evidence and citations
- An unsupported question that receives an "I don't know" response
- Retrieval evaluation
- FastAPI endpoint

## Results

Evaluation was run against the 20-question golden set.

| Metric | Result |
|---|---:|
| Golden set questions | 20 |
| Recall@5 | 0.950 (19/20) |
| Hit rate@5 | 0.950 (19/20) |
| Automated tests | 10 passed |

The latest evaluation output is saved in `results/eval_latest.json`. Evaluation questions and expected evidence are maintained in `golden.json`.

## Features

- Custom RAG pipeline without a RAG framework
- Document loading from supported file formats, including PDF
- OCR support for scanned PDFs using Tesseract
- Custom chunking with configurable size and overlap
- Local embedding and vector cache
- Top-k retrieval with a minimum similarity score
- Gemini answer generation with structured JSON output
- Groq fallback using the official Python SDK
- Source and chunk-level citation validation
- Grounded refusal behavior for unsupported questions
- Token usage tracking and Gemini cost estimation
- Retrieval evaluation using a golden dataset
- FastAPI endpoint with request validation
- Automated tests using pytest

## Architecture

```text
Documents (data/)
       |
       v
Document Loader + PDF OCR
       |
       v
Custom Chunker
(800 characters, 150 overlap)
       |
       v
Embedding Model
       |
       v
Local Vector Store
       |
Question --> Query Embedding
                    |
                    v
              Top-k Retriever
           (k=5, min_score=0.30)
                    |
                    v
          Retrieved Evidence
                    |
                    v
        Gemini Answer Generation
                    |
             On failure
                    v
            Groq Fallback
                    |
                    v
      Structured Answer + Citations
       or Grounded Refusal
```

## Main Components

| Component | Description |
|---|---|
| `src/loader.py` | Loads documents and extracts text, including OCR for scanned PDFs. |
| `src/chunker.py` | Splits documents into overlapping chunks. |
| `src/embedder.py` | Generates embeddings and manages local vector caching. |
| `src/retriever.py` | Retrieves relevant chunks using vector similarity and score thresholds. |
| `src/answerer.py` | Generates grounded answers, validates citations, and handles LLM fallback. |
| `ask.py` | CLI interface for asking questions. |
| `api.py` | FastAPI application exposing the RAG pipeline. |
| `scripts/evaluate.py` | Evaluates retrieval performance against the golden set. |
| `tests/` | Automated tests for core logic, API, cost tracking, and fallback behavior. |

## Setup

### Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Google Gemini API key
- Groq API key (optional, for fallback)
- Tesseract OCR (for scanned PDF support)

### Installation

1. Clone the repository.
2. Create the environment file:

   ```powershell
   Copy-Item .env.example .env
   ```

3. Configure your API keys in `.env`.

   Do not commit `.env` or expose your API keys.

4. Install dependencies:

   ```powershell
   uv sync
   ```

## Usage

### Ask a question using the CLI

```powershell
uv run ask.py "What should be done before major WordPress updates?"
```

Optional retrieval parameters:

```powershell
uv run ask.py "Your question" --top-k 5 --chunk-size 800 --overlap 150 --min-score 0.30
```

### Run the API

Start the development server:

```powershell
uv run uvicorn api:app --reload
```

API endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health check |
| POST | `/ask` | Ask a question using the RAG pipeline |

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Example request:

```json
{
  "question": "What should be done before major WordPress updates?",
  "top_k": 5,
  "min_score": 0.30
}
```

### Run tests

```powershell
uv run pytest
```

### Run retrieval evaluation

```powershell
uv run python scripts/evaluate.py
```

## LLM Cost Analysis

Gemini token usage and estimated costs are recorded in:

```text
results/cost_log.jsonl
```

Cost estimation uses configured input and output token rates.

```text
Estimated cost =
(input tokens * input price per million / 1,000,000)
+
(output tokens * output price per million / 1,000,000)
```

Example from a test query:

| Item | Value |
|---|---:|
| Model | `gemini-3.5-flash-lite` |
| Input tokens | 193 |
| Output tokens | 70 |
| Total tokens | 263 |
| Estimated cost | $0.0002329 |

This is an individual example, not the average cost of 10 questions. Actual costs depend on usage and current provider pricing. Groq fallback token usage is captured, but fallback cost is not currently calculated.

## Engineering Decisions

- **Custom implementation:** Chunking, embedding, retrieval, and answer generation are implemented as project components.
- **Chunking:** 800-character chunks with 150-character overlap provide context while limiting chunk size.
- **Retrieval:** Top 5 chunks are retrieved with a minimum similarity score of 0.30.
- **Grounded generation:** The answerer is instructed to use retrieved evidence and cite sources.
- **Citation validation:** Generated citations are checked against the retrieved chunks.
- **Refusal behavior:** Unsupported questions return "I don't know based on the provided documents."
- **Local vector cache:** Embeddings are cached to reduce repeated computation.
- **LLM fallback:** Groq is used when Gemini generation fails.
- **Evaluation:** A 20-question golden set measures retrieval quality reproducibly.
- **API testing:** FastAPI endpoints are tested using pytest and TestClient.

## Project Structure

```text
.
├── ask.py
├── api.py
├── golden.json
├── data/
├── src/
│   ├── loader.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── retriever.py
│   └── answerer.py
├── scripts/
│   └── evaluate.py
├── tests/
│   ├── test_api.py
│   ├── test_core.py
│   ├── test_cost_tracker.py
│   └── test_fallback.py
├── vector_store/
├── results/
│   ├── eval_latest.json
│   └── cost_log.jsonl
├── .env.example
├── pyproject.toml
└── README.md
```

## Limitations

- Answer quality depends on the coverage and quality of indexed documents.
- Retrieval metrics reflect the golden set and may not represent every user query.
- Cost estimates use configured model pricing and may change.
- Groq fallback costs are not currently calculated.
- The API is intended for local development and does not include production authentication or deployment configuration.
