# RAG from Scratch

A Retrieval-Augmented Generation (RAG) system that answers questions over a document collection using a custom chunking and retrieval pipeline. Answers are returned as structured JSON with source citations, and the system abstains when the available documents do not support an answer.

## Demo

**Video:** [Add your demo video link here](VIDEO_LINK_HERE)

The demo should show two questions answered with citations and one question outside the knowledge base that receives an “I don't know” response.

## Results

Evaluation was run against the 20-question golden set.

| Metric | Result |
|---|---:|
| Questions in golden set | 20 |
| Recall@5 | 1.000 (20/20) |
| Hit rate@5 | 1.000 (20/20) |

The latest evaluation output is saved in `results/eval_latest.json`. The evaluation questions and expected evidence are maintained in `golden.json`.

## Architecture

```text
Documents (data/)
      |
      v
Document loader
      |
      v
Custom chunker
(chunk size: 800 characters; overlap: 150)
      |
      v
Embedding model
      |
      v
Vector store (local)
      |
Question --> Query embedding
                 |
                 v
          Top-k retriever
          (k = 5; min score = 0.30)
                 |
                 v
        Retrieved text chunks
                 |
                 v
        Gemini answer generation
                 |
                 v
 Structured answer + citations
 or a grounded refusal
```

### Main components

- **Loader (`src/loader.py`)** — loads the project’s document collection, including PDF documents.
- **Chunker (`src/chunker.py`)** — splits source documents into overlapping chunks.
- **Embedder (`src/embedder.py`)** — creates embeddings and manages the local vector cache.
- **Retriever (`src/retriever.py`)** — retrieves relevant chunks using vector similarity and configured thresholds.
- **Answerer (`src/answerer.py`)** — generates a structured answer grounded in retrieved content and includes citations; returns an abstention when evidence is insufficient.
- **CLI (`ask.py`)** — provides an interface to ask questions from the terminal.
- **Evaluation (`scripts/evaluate.py`)** — evaluates retrieval against the golden set and reports Recall@5 and Hit rate@5.

## Setup

### Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Google Gemini API key

### Install

1. Clone the repository.
2. Create your environment file from the example:

   ```powershell
   Copy-Item .env.example .env
   ```

3. Add your Gemini API key to `.env`. **Do not commit this file or expose your API key.**
4. Install dependencies:

   ```powershell
   uv sync
   ```

## Usage

Ask a question:

```powershell
uv run ask.py "What should be done before major WordPress updates?"
```

Optional retrieval parameters:

```powershell
uv run ask.py "Your question" --top-k 5 --chunk-size 800 --overlap 150 --min-score 0.30
```

Run tests:

```powershell
uv run pytest
```

Run the retrieval evaluation:

```powershell
uv run python scripts/evaluate.py
```

## LLM Cost Analysis

The application captures token usage from Gemini responses and records usage and estimated cost in `results/cost_log.jsonl`.

Cost is estimated using the configured model’s input and output token rates:

```text
Estimated cost =
(input tokens × input price per million / 1,000,000)
+ (output tokens × output price per million / 1,000,000)
```

Example from a test query:

| Item | Value |
|---|---:|
| Model | `gemini-3.5-flash-lite` |
| Input tokens | 193 |
| Output tokens | 70 |
| Total tokens | 263 |
| Estimated cost | $0.0002329 |

This is an individual example, not the required 10-question average. Actual costs depend on token usage and the provider’s current pricing.

## Engineering Decisions

- **No RAG framework:** the chunking, embedding pipeline, retrieval, and answer flow are implemented as project components.
- **Chunking:** 800-character chunks with 150-character overlap provide surrounding context while limiting chunk size.
- **Retrieval:** retrieve the top 5 chunks and apply a minimum similarity score of 0.30.
- **Grounded answers:** the answerer is instructed to rely on retrieved evidence and include citations.
- **Refusal behavior:** when the supplied documents do not contain sufficient evidence, the system returns an “I don't know” response without citations.
- **Local vector cache:** embeddings are cached locally to avoid recomputing them on every run.
- **Evaluation:** the 20-question golden set is used to measure retrieval quality reproducibly.

## Project Structure

```text
.
├── ask.py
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
├── vector_store/
├── results/
│   ├── eval_latest.json
│   └── cost_log.jsonl
├── .env.example
├── pyproject.toml
└── README.md
```

## Limitations

- Answer quality depends on the coverage and quality of the indexed documents.
- Retrieval metrics measure the golden set and may not represent every user query.
- Cost estimates are based on the model pricing configured in the project and may change.
- The current interface is command-line based.
