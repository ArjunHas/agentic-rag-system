# RAG Project — Agentic PDF Q&A

A small **agentic RAG** app: ingest PDFs into **Qdrant**, then answer questions with a multi-step retrieval workflow orchestrated by **Inngest** and exposed via **FastAPI**.

## Tech stack

| Layer | Technology |
|-------|------------|
| API | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) |
| Workflows | [Inngest](https://www.inngest.com/) (durable steps for ingest & query) |
| Vector DB | [Qdrant](https://qdrant.tech/) (`qdrant-client`) |
| Embeddings & chat | [OpenAI](https://platform.openai.com/) (`text-embedding-3-large`, `gpt-4o-mini`) |
| PDF loading & chunking | [LlamaIndex](https://www.llamaindex.ai/) (`PDFReader`, `SentenceSplitter`) |
| Types | [Pydantic](https://docs.pydantic.dev/) |

## Agentic RAG workflow

Ingest is a straight pipeline: **load PDF → chunk → embed → upsert to Qdrant**.

Query is agentic and runs as Inngest steps (`rag/query_pdf_ai`):

```mermaid
flowchart LR
    Q[User question] --> P[Plan]
    P --> R[Retrieve]
    R --> E[Evaluate]
    E -->|enough context| A[Answer]
    E -->|not enough| F[Insufficient message]
```

### 1. Plan

The LLM reads the user question and writes a short **retrieval plan**: what to look for and which angles to search.

### 2. Retrieve

From the plan, the agent generates **2–3 search queries**, then for each query:

- embed the query (`text-embedding-3-large`)
- search Qdrant (`top_k` hits per query)
- collect chunks with metadata: `source`, `chunk_index`, `text`
- **deduplicate** by `(source, chunk_index)`

### 3. Evaluate

The LLM reviews the merged context and decides whether it is **enough** to answer the question (`enough_context: true | false`).

### 4. Refine / answer

- If context is **sufficient** → generate an answer **only from retrieved chunks** (with source/chunk citations in the prompt).
- If context is **not sufficient** → return:

  > I could not find enough information in the provided documents to answer that.

The function output (`RAGQueryResult`) includes:

- `answer`
- `sources` — unique document sources
- `num_contexts` — deduplicated chunk count
- `retrieval_queries` — queries used for search
- `enough_context`

View runs and step output in the **Inngest dev UI** (default `http://localhost:8288`).

## Prerequisites

- Python 3.11+
- [OpenAI API key](https://platform.openai.com/api-keys)
- [Docker](https://www.docker.com/) (for Qdrant), or a running Qdrant instance at `http://localhost:6333`
- [Node.js](https://nodejs.org/) (for Inngest dev server CLI)

## Setup

```bash
cd /path/to/RAGProjectAH

# Create venv and install dependencies (uv or pip)
uv sync
# or: pip install -e .

# Create .env in the project root (see below)
```

`.env` example:

```env
OPENAI_API_KEY=sk-...
```

## Run locally

Use **three terminals** (plus Qdrant).

### 1. Qdrant

```bash
docker run -p 6333:6333 -p 6334:6334 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant
```

Qdrant UI / health: `http://localhost:6333/dashboard`

The app uses collection `docs` (3072-dim cosine vectors). It is created automatically on first upsert.

### 2. FastAPI

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

- API: `http://127.0.0.1:8000`
- OpenAPI docs: `http://127.0.0.1:8000/docs`
- Inngest serve endpoint: `http://127.0.0.1:8000/api/inngest`

### 3. Inngest dev server

```bash
npx inngest-cli@latest dev \
  -u http://127.0.0.1:8000/api/inngest \
  --no-discovery
```

Dev UI: `http://localhost:8288`

## Ingest a PDF

`POST /ingest` sends an Inngest event `rag/ingest_pdf`. The function chunks the PDF, embeds chunks, and upserts points with payload `{ source, chunk_index, text }`.

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "pdf_path": "/absolute/path/to/your/document.pdf",
    "source_id": "my-document"
  }'
```

Response:

```json
{ "event_ids": ["..."] }
```

Track progress in the Inngest UI under **RAG: Ingest PDF**. `source_id` defaults to `pdf_path` if omitted.

**Re-ingest** after workflow changes so every chunk has `chunk_index` in Qdrant.

## Query a PDF

`POST /query` sends `rag/query_pdf_ai`, which runs the agentic workflow above.

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main topic of the document?",
    "top_k": 5
  }'
```

Response:

```json
{ "event_ids": ["..."] }
```

Open the run in the Inngest UI to see the final payload, for example:

```json
{
  "answer": "...",
  "sources": ["my-document"],
  "num_contexts": 8,
  "retrieval_queries": ["...", "...", "..."],
  "enough_context": true
}
```

## Project layout

| File | Role |
|------|------|
| `main.py` | FastAPI app, Inngest functions, `/ingest` and `/query` routes |
| `rag_agent.py` | Plan, query generation, evaluate, answer helpers |
| `data_loader.py` | PDF load, chunking, OpenAI embeddings |
| `vector_db.py` | Qdrant upsert & search |
| `custom_types.py` | Pydantic models for events and API |

## Troubleshooting

- **Qdrant connection errors** — ensure Docker Qdrant is up on port `6333`.
- **Inngest functions not running** — confirm the dev server points at `http://127.0.0.1:8000/api/inngest` and FastAPI is running.
- **Empty or weak answers** — ingest the PDF first; try a higher `top_k` or rephrase the question.
- **Stale chunks** — re-run ingest so payloads include `chunk_index`.
