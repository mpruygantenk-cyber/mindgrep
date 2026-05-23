# mindgrep

**AI-powered semantic search for your markdown notes.**

Index your markdown notes folder, then search and ask questions in natural
language. Think "grep" but it understands meaning, not just exact string
matches.

Built with Claude Code as a proof-of-work project.

## Features

- **Semantic search** -- find notes by meaning, not keywords
- **RAG question-answering** -- ask questions and get answers grounded in your notes
- **Multi-provider LLM** -- Anthropic Claude, OpenAI GPT, or Xiaomi MiMo (swap via config)
- **Offline indexing** -- local embedding model, no API calls needed to build the index
- **Source citations** -- every answer links back to the exact file and section
- **Rich terminal UI** -- color-coded results, progress bars, markdown rendering

## Installation

```bash
git clone https://github.com/mpruygantenk-cyber/mindgrep.git
cd mindgrep
pip install -e .
```

First run will download the embedding model (~80 MB, cached locally).

## Quickstart

```bash
# 1. Index your markdown notes
mindgrep index ~/notes

# 2. Search by meaning
mindgrep search "ideas about productivity systems"

# 3. Ask a question (requires LLM API key)
export ANTHROPIC_API_KEY="sk-ant-..."
mindgrep ask "What did I write about sleep habits?"

# 4. Check index stats
mindgrep status
```

## Commands

### `mindgrep index <directory>`

Walk a directory recursively, chunk every `.md` / `.markdown` file, embed
the chunks, and persist the index to `~/.mindgrep/`.

```
$ mindgrep index ~/notes
Loading embedding model all-MiniLM-L6-v2 ...
Embedding dimension: 384
Indexing /home/user/notes

daily/2026-05-23.md (3 chunks)
projects/mindgrep/design.md (7 chunks)
...

Done. Indexed 12 files, 45 chunks.
Index stored at ~/.mindgrep
```

### `mindgrep search <query>`

Semantic search over the current index. Returns ranked results with
similarity scores and source file/line references.

```
$ mindgrep search "RAG pipeline design"
5 result(s) for "RAG pipeline design"

#1  RAG Architecture  (score: 0.847)
┌──────────────────────────────────────────────┐
│ The RAG pipeline has three stages: retrieve, │
│ augment, generate. Retrieval uses cosine ... │
└──────────────────────────────────────────────┘
        projects/mindgrep/design.md  lines 12-34

#2  Embedding Strategy  (score: 0.792)
...
```

### `mindgrep ask <question>`

Full RAG: retrieves relevant chunks, builds a context-augmented prompt,
and asks the configured LLM to answer.

```bash
$ mindgrep ask "What embedding model does mindgrep use?"
# Searches notes, then calls LLM...

Answer:
┌──────────────────────────────────────────────┐
│ mindgrep uses all-MiniLM-L6-v2, a 384-       │
│ dimensional sentence transformer that runs   │
│ locally on CPU. It was chosen because it's   │
│ small (80 MB) and fast enough for personal   │
│ note collections. (Source: projects/mindgrep │
│ /design.md, Section "Embedding Strategy")    │
└──────────────────────────────────────────────┘

Sources:
  projects/mindgrep/design.md [score: 0.847] [RAG Architecture]
  projects/mindgrep/design.md [score: 0.792] [Embedding Strategy]
```

### `mindgrep status`

```
           mindgrep Index Status
┌──────────────────────┬──────────────────────┐
│ Metric               │ Value                │
├──────────────────────┼──────────────────────┤
│ Index directory      │ ~/.mindgrep          │
│ Embedding model      │ all-MiniLM-L6-v2     │
│ Total chunks         │ 45                   │
│ Total files          │ 12                   │
│ Embedding dimension  │ 384                  │
│ LLM provider         │ anthropic            │
└──────────────────────┴──────────────────────┘
```

## Configuration

All settings via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MINDGREP_LLM_PROVIDER` | `anthropic` | LLM backend: `anthropic`, `openai`, `mimo` |
| `ANTHROPIC_API_KEY` | — | Anthropic API key |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `MIMO_API_KEY` | — | MiMo API key |
| `MIMO_BASE_URL` | `https://100t.xiaomimimo.com/v1` | MiMo endpoint |
| `MINDGREP_EMBED_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `MINDGREP_INDEX_DIR` | `~/.mindgrep` | Where to store the index |
| `MINDGREP_TOP_K` | `5` | Chunks to retrieve per query |
| `MINDGREP_CHUNK_MAX` | `2000` | Max characters per chunk |
| `MINDGREP_CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `MINDGREP_MIN_SIMILARITY` | `0.3` | Minimum cosine similarity threshold |

## Roadmap

- [ ] Watch mode -- auto-reindex on file changes (inotify/polling)
- [ ] Full-text + semantic hybrid search (BM25 + embeddings)
- [ ] Web UI with Streamlit or FastHTML
- [ ] Multiple index profiles (work notes, personal notes, shared notes)
- [ ] PDF and plaintext support beyond markdown
- [ ] Chat mode -- multi-turn conversation with note context
- [ ] Embedding provider abstraction (OpenAI embeddings, Cohere)

## License

MIT License

Copyright (c) 2026 mpruygantenk-cyber

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
