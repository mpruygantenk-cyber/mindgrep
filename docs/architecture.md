# mindgrep Architecture

## Data Flow

```
User
 │
 ├── mindgrep index <dir>
 │    │
 │    ▼
 │  ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌───────────┐
 │  │  walk    │────▶│  chunk   │────▶│  embed   │────▶│  store    │
 │  │  .md     │     │  by H2   │     │  ST/API  │     │  JSON+npy │
 │  └──────────┘     └──────────┘     └──────────┘     └───────────┘
 │                                                      ~/.mindgrep/
 │
 ├── mindgrep search "query"
 │    │
 │    ▼
 │  ┌──────────┐     ┌───────────┐     ┌──────────┐
 │  │  embed   │────▶│  cosine   │────▶│  render  │
 │  │  query   │     │  sim top-k│     │  results │
 │  └──────────┘     └───────────┘     └──────────┘
 │                           │
 │                           │ chunks[]
 │                           ▼
 ├── mindgrep ask "question" ──────────┐
 │    │                                │
 │    ▼                                ▼
 │  ┌──────────┐     ┌───────────┐   ┌──────────┐   ┌──────────┐
 │  │  embed   │────▶│  retrieve │──▶│  augment │──▶│  LLM     │
 │  │  query   │     │  top-k    │   │  prompt  │   │  chat()  │
 │  └──────────┘     └───────────┘   └──────────┘   └──────────┘
 │                                                         │
 │                                                         ▼
 └── mindgrep status                                   answer + sources
```

## Module Map

```
mindgrep/
  cli.py         Entry point, argparse + rich rendering
  config.py      Dataclass wiring env vars → app settings
  llm.py         LLM ABC + 3 backends (Anthropic, OpenAI, MiMo)
  chunker.py     Markdown → Chunk[] (heading-aware splitting)
  embedder.py    Embedder ABC + SentenceTransformers impl
  store.py       VectorStore (JSON metadata + numpy embeddings)
  indexer.py     Orchestrates walk → chunk → embed → store
  searcher.py    Semantic search + RAG ask pipeline
```

## Trade-offs

| Decision | Choice | Rationale | Alternative |
|----------|--------|-----------|-------------|
| Vector store | JSON + .npy files | Zero-dependency, portable, human-readable debug | ChromaDB, FAISS, LanceDB |
| Embedding model | all-MiniLM-L6-v2 (384d) | Small (80 MB), fast on CPU, good recall | text-embedding-3-small (API), BGE-large |
| Chunk strategy | H1/H2 heading split | Preserves section integrity, traceable sources | Recursive char split, semantic split |
| LLM interface | ABC + factory function | Swappable backends, testable with stubs | Direct SDK calls per command |
| CLI framework | argparse + rich | Stdlib parsing, no new CLI DSL to learn | Click, Typer, Fire |
| Dependency on LLM | Only for `ask` subcommand | `index` and `search` work offline | LLM-required for everything |
| Lazy SDK imports | Import inside `_get_client()` | Fast CLI startup, no import penalty for unused providers | Top-level imports |

## Prompt Strategy

The RAG prompt (see `searcher.py:_RAG_PROMPT`) uses a constrained format:

- **System-like preamble** in the user message: "You are a research assistant..."
- **Context block** delimited with `--- NOTES ---` markers
- **Explicit citation instruction**: "Cite the file path and heading for every fact"
- **Honesty instruction**: "If the notes do not contain enough information, say so clearly"

This keeps the model grounded in the retrieved chunks and reduces hallucination.
