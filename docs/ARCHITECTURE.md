# Architecture

The [README](../README.md) gives the overview; this is the module-level reference.

## Modules

| Module | Role |
| --- | --- |
| `loaders.py` | Read `.md`, `.txt` and `.pdf` files |
| `chunking.py` | Recursive chunking with overlap |
| `embeddings.py` | `hashing` (offline, deterministic) and `sentence-transformers` embedders |
| `bm25.py` | Keyword index |
| `store.py` | Persisted vector store; records the embedder that built it |
| `retriever.py` | Dense and BM25 retrieval, Reciprocal Rank Fusion, rerankers |
| `generator.py` | Claude generation with a context-only prompt and `[n]` citations; extractive fallback |
| `pipeline.py` | Ties ingestion, retrieval and generation together |
| `evaluate.py` | Hit@k and MRR over `eval/dataset.jsonl` |
| `api.py`, `cli.py` | FastAPI service and the `ragpipe` command |

## Query flow

```mermaid
flowchart TD
    Q([Question]) --> D[Dense search]
    Q --> B[BM25 search]
    D --> F[RRF fusion]
    B --> F
    F --> R[Rerank]
    R --> G[Generate with citations]
    G --> A([Answer])
```

## Design notes

- RRF uses ranks only, so dense and BM25 scores need no calibration.
- The offline `hashing` embedder makes tests and CI deterministic and network-free.
- A mismatch between the index's embedder and the configured one raises an error instead of silently returning poor results.

## Known limitations

- The demo corpus has 8 chunks, so the bundled evaluation only shows the harness works.
- The built-in vector store is not meant for large corpora.
