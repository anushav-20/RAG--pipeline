# Contributing

## Workflow

1. Create a branch from `main`: `feat/qdrant-store`, `fix/pdf-loader`, `docs/readme`.
2. Make your change with tests.
3. Run `ruff check src tests` and `pytest -q`. CI also runs `ragpipe ingest data/docs && ragpipe eval eval/dataset.jsonl`.
4. Open a pull request using the checklist below.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/).

## Where does my code go?

| You're adding… | Put it in |
| --- | --- |
| A file format | `src/ragpipe/loaders.py` |
| A retrieval or reranking method | `src/ragpipe/retriever.py` |
| An embedder | `src/ragpipe/embeddings.py` |
| An API route | `src/ragpipe/api.py` |
| UI changes | `frontend/src/` |

## Pull request checklist

- [ ] `ruff check src tests` and `pytest -q` pass
- [ ] Retrieval changes were checked with `ragpipe eval eval/dataset.jsonl`
- [ ] No secrets committed
- [ ] README and `docs/ARCHITECTURE.md` updated if behaviour changed
