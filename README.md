# ragpipe — Hybrid-Search RAG Pipeline with Cited Answers

[![CI](https://github.com/anushav-20/rag--pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/anushav-20/rag--pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![React](https://img.shields.io/badge/React-61DAFB?logo=react&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-646CFF?logo=vite&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

ragpipe is a compact, production-style Retrieval-Augmented Generation pipeline. It ingests documents, retrieves with **hybrid search** (BM25 and dense embeddings fused with Reciprocal Rank Fusion), **reranks**, and generates **grounded, cited answers with Claude**. It comes with an **evaluation harness**, a **FastAPI service**, a **React UI**, **Docker** and **CI**.

> **Stack:** Python · FastAPI · Anthropic Claude · BM25 · sentence-transformers (optional) · React · Vite · pytest · ruff · GitHub Actions · Docker

**Runs with or without a key:** without `ANTHROPIC_API_KEY` it falls back to an extractive answer and a hashing embedder, so everything can be tried offline.

---

## Contents

- [Why I built this](#why-i-built-this)
- [Screenshots](#screenshots)
- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [API](#api)
- [Scripts](#scripts)
- [Project structure](#project-structure)
- [Architecture](#architecture)
- [Testing](#testing)
- [Security](#security)
- [Deployment](#deployment)
- [Configuration](#configuration)
- [Extending the project](#extending-the-project)
- [Future improvements](#future-improvements)
- [Further documentation](#further-documentation)

---

## Why I built this

The design choices behind the pipeline, and the reason for each:

| Choice | Reason |
| --- | --- |
| Hybrid BM25 + dense | Dense catches paraphrase, BM25 catches exact IDs and acronyms; RRF fuses them without score normalisation |
| Reranking stage | Cheap recall first, precise ordering second (pluggable cross-encoder) |
| Cited, context-only prompt with abstention | Reduces hallucination; every claim is traceable to a source chunk |
| Pluggable embedder, reranker and generator | Offline `hashing` embedder for tests and CI; `sentence-transformers` for real semantics |
| Evaluation harness (Hit@k, MRR) in CI | Prevents silent quality regressions when chunking or models change |
| Index-embedder mismatch guard | Fails loudly instead of returning garbage |

## Screenshots

| UI |
| --- |
| ![UI screenshot](docs/screenshot.png) |

## Features

| Area | What it does |
| --- | --- |
| **Ingestion** | Loads `.md`, `.txt` and `.pdf` files, with recursive chunking and overlap |
| **Hybrid retrieval** | Dense top-N and BM25 top-N fused with Reciprocal Rank Fusion; switch between hybrid, dense and BM25 modes |
| **Reranking** | Pluggable reranker over the fused candidates (a cross-encoder is available through the `local` extra) |
| **Grounded answers** | Claude is prompted with the retrieved context only and cites sources as `[n]`; it abstains when the context does not support an answer |
| **Offline fallback** | Without an API key, an extractive answer is returned instead |
| **Evaluation** | `ragpipe eval` compares dense, BM25, hybrid and hybrid + rerank with Hit@k and MRR on a labelled dataset |
| **API and UI** | FastAPI service (ask, upload, stats, delete) and a React UI where `[n]` citations jump to the source passage |
| **Safety checks** | Index-embedder mismatch guard; upload size limit and file-type check |

## How it works

```mermaid
flowchart LR
    D[Docs .md / .txt / .pdf] --> LO[Load]
    LO --> CH[Recursive chunking + overlap]
    CH --> EM[Embed]
    EM --> VS[(Vector store, persisted)]
    CH --> BM[(BM25 index)]
    Q([Question]) --> DN[Dense top-N]
    Q --> BN[BM25 top-N]
    VS --> DN
    BM --> BN
    DN --> RRF[RRF fusion]
    BN --> RRF
    RRF --> RR[Reranker]
    RR --> TK[Top-k chunks]
    TK --> CL[Claude: context-only, cites n]
    CL --> A([Answer with citations])
    CL -.-> ID([Abstains if unsupported])
```

## Quick start

### Full app (backend + frontend)

Requires Python 3.10+ and Node 18+.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=sk-ant-...                   # optional; without it answers are extractive
npm install                                           # installs root + frontend deps
npm run dev                                           # FastAPI on :8000 + React (Vite) on :5173
```

Open `http://localhost:5173`. The sample docs are indexed on first start; upload your own PDF, Markdown or text files from the sidebar, switch the retrieval mode, and click `[n]` citations to jump to the source passage.

### CLI and API only

```bash
pip install -e ".[dev]"            # add ".[local]" for sentence-transformers + cross-encoder
cp .env.example .env && export ANTHROPIC_API_KEY=sk-ant-...
ragpipe ingest data/docs
ragpipe ask "What does Reciprocal Rank Fusion compute?"
ragpipe eval eval/dataset.jsonl    # compares dense / bm25 / hybrid / hybrid+rerank
ragpipe serve                      # POST /ask  with {"question": "...", "k": 5}
```

For better retrieval set `RAG_EMBEDDER=sentence-transformers` (default model `BAAI/bge-small-en-v1.5`) and re-ingest.

### Docker

```bash
docker build -t ragpipe . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY ragpipe
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"What is MRR?"}'
```

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Health check |
| GET | `/stats` | Index statistics |
| POST | `/ask` | Body `{"question": "...", "k": 5}`. Returns a cited answer |
| POST | `/upload` | Upload documents (size and type checked) |
| DELETE | `/documents/{name}` | Remove a document from the index |

## Evaluation

`eval/dataset.jsonl` holds questions with labelled relevant sources and keywords (passage-level relevance). Output on the bundled demo corpus:

| Mode | Hit@5 | MRR |
| --- | ---: | ---: |
| dense | 1.00 | 0.933 |
| bm25 | 1.00 | 0.883 |
| hybrid (RRF) | 1.00 | 0.950 |

> The demo corpus is only 8 chunks, so these numbers show the harness works, not benchmark-grade quality. Point `ragpipe ingest` at your own corpus and extend the dataset to 50+ questions for meaningful numbers.

## Scripts

| Command | Description |
| --- | --- |
| `npm run dev` | FastAPI on port 8000 and the Vite UI on 5173, together |
| `npm run dev:api` / `npm run dev:web` | Run only the API or only the UI |
| `npm run build` | Production build of the frontend |
| `pytest -q` | Run the tests |
| `ruff check src tests` | Lint |
| `ragpipe ingest`, `ask`, `eval`, `serve` | CLI commands |

## Project structure

```
ragpipe/
├── src/ragpipe/
│   ├── loaders.py        # .md / .txt / .pdf
│   ├── chunking.py       # recursive chunking with overlap
│   ├── embeddings.py     # hashing (offline) and sentence-transformers
│   ├── bm25.py           # keyword index
│   ├── store.py          # persisted vector store
│   ├── retriever.py      # hybrid retrieval, RRF, rerankers
│   ├── generator.py      # Claude generation with citations
│   ├── pipeline.py       # ties the stages together
│   ├── evaluate.py       # Hit@k and MRR
│   ├── api.py            # FastAPI: ask, upload, stats, delete
│   ├── cli.py            # ragpipe command
│   └── config.py, types.py
├── frontend/             # React + Vite UI
├── tests/test_pipeline.py
├── data/docs/            # sample documents
├── eval/dataset.jsonl    # labelled questions
├── Dockerfile
└── .github/workflows/ci.yml
```

## Architecture

- Every stage sits behind a small interface (embedder, reranker, generator), so one can be swapped without touching the others.
- The vector store is a simple persisted store; the roadmap replaces it with Qdrant or pgvector for scale.
- The index records which embedder built it and refuses to be queried with another one.
- More detail in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Testing

`tests/test_pipeline.py` has 9 test functions covering the pipeline. CI runs `ruff check`, `pytest` and then `ragpipe ingest data/docs && ragpipe eval eval/dataset.jsonl` on Python 3.10 and 3.12, so a retrieval regression shows up in the evaluation step.

```bash
pytest -q
```

## Security

- Uploads: file names are reduced to their base name, only supported extensions are accepted, and files larger than 20 MB are rejected.
- CORS: the API allows the origins in `RAG_CORS` (default `http://localhost:5173`).
- Secrets: the API key is read from the environment; keep `.env` local.
- There is no authentication, so do not expose the API publicly without adding it.
- Retrieved documents are placed in the prompt, so a malicious document could try to steer the model. The prompt restricts answers to the retrieved context and requires citations, which limits but does not eliminate this.

## Deployment

A `Dockerfile` builds the API (`docker build -t ragpipe .`) and the frontend builds with `npm run build`. I have not deployed this to a cloud service. For scale, the roadmap replaces the built-in vector store with Qdrant or pgvector.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | unset | Enables Claude generation; without it answers are extractive |
| `RAG_MODEL` | `claude-opus-5-5` in `.env.example` | Claude model used for generation |
| `RAG_EMBEDDER` | `hashing` | `hashing` (offline) or `sentence-transformers` |
| `RAG_INDEX_DIR` | `index` | Where the index is persisted |
| `RAG_CORS` | `http://localhost:5173` | Comma-separated allowed origins |

## Extending the project

- **New embedder or reranker:** implement the interface in `embeddings.py` or `retriever.py` and select it with `RAG_EMBEDDER`.
- **New file type:** add a loader in `loaders.py`.
- **Better evaluation:** add labelled questions to `eval/dataset.jsonl`.

## Future improvements

What I'd build next, roughly in priority order:

1. Swap the `VectorStore` for Qdrant or pgvector (HNSW) at scale.
2. LLM-as-judge faithfulness metric, query rewriting and streaming responses.
3. Metadata filters and per-user access control at retrieval time.
4. Authentication for the API.

## Further documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): modules and data flow
- [`CONTRIBUTING.md`](CONTRIBUTING.md): workflow and checklist
- [`CHANGELOG.md`](CHANGELOG.md)

---

Built by Anusha V · https://www.linkedin.com/in/anushav20
