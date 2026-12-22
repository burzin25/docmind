<div align="center">

# 🔎 DocMind

**Ask questions over your PDFs and get cited answers — powered by hybrid search.**

Keyword search (BM25) + semantic search (embeddings) + cross-encoder reranking + LLM generation, wired into one local, no-cloud-vendor-required pipeline.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![FAISS](https://img.shields.io/badge/vector%20store-FAISS-green)]()
[![License](https://img.shields.io/badge/license-MIT-lightgrey)]()

</div>

---

## What this is

Most "chat with your PDF" demos use *only* semantic search — an embedding
model turns text into vectors and finds what's similar in meaning. That
works well for paraphrased questions, but it quietly fails on anything that
depends on exact wording: model names, version numbers, acronyms, IDs.
Ask a pure-embedding system "what does **RAG** stand for" and it may
retrieve a passage *about* RAG without ever surfacing the one sentence
that literally spells out the acronym.

**DocMind fixes that by searching two ways at once and merging the
results** — the same idea production search systems (Elasticsearch, Vespa,
Pinecone's hybrid mode) use, built here from first principles so every
step is visible and swappable.

> Started as a practice notebook on Pinecone's hybrid search API (3 hardcoded
> sentences, no generation, no eval). This version adds real PDF ingestion, a
> fully local retriever, reranking, cited answers, and a benchmark that
> measures whether each stage helps instead of just asserting it.

---

## How it works

```mermaid
flowchart TD
    A["📄 PDFs<br/><code>data/raw/*.pdf</code>"] --> B["Extract text per page<br/><i>pymupdf</i>"]
    B --> C["Chunk into ~800-char passages<br/><i>src/text_utils.py</i>"]

    C --> D["🧠 Dense embeddings<br/><i>all-MiniLM-L6-v2</i>"]
    C --> E["🔤 BM25 keyword index<br/><i>rank_bm25</i>"]

    D --> F[("FAISS vector index")]
    E --> G[("BM25 index")]

    F --> H["Reciprocal Rank Fusion<br/>merges both ranked lists"]
    G --> H

    H --> I["Cross-encoder reranker<br/>re-scores top ~20 candidates<br/><i>ms-marco-MiniLM-L-6-v2</i>"]
    I --> J["Top-k chunks"]
    J --> K["🤖 Groq LLM<br/><i>Groq API</i>"]
    K --> L["✅ Answer with inline citations<br/><code>[1] [2] [3]</code>"]

    style A fill:#e8f0fe,stroke:#4285f4
    style L fill:#e6f4ea,stroke:#34a853
    style H fill:#fff3e0,stroke:#fb8c00
    style I fill:#fff3e0,stroke:#fb8c00
```

**Two phases, two entry points:**

| Phase | When it runs | Script |
|---|---|---|
| **Ingest** (top of the diagram, down to the two indexes) | Once per document set, or whenever you add new PDFs | `python -m src.ingest` |
| **Query** (everything from Reciprocal Rank Fusion down) | Every time you ask a question | `python cli.py "..."` or the Streamlit app |

Ingestion is the slow, one-time cost (embedding a whole corpus). Querying
only embeds *one* short question and searches pre-built indexes, so it
stays fast even as the corpus grows.

---

## Why each piece is there

| Stage | What it catches | What it misses alone |
|---|---|---|
| **BM25 (sparse)** | Exact keywords, acronyms, numbers, names | Paraphrases, synonyms, conceptual matches |
| **Dense embeddings** | Meaning and paraphrase ("car" ≈ "automobile") | Exact strings — can blur distinct entities together |
| **Reciprocal Rank Fusion** | Combines both rankings *without* needing to hand-tune a weighting between two differently-scaled scores | — |
| **Cross-encoder reranker** | Reads the query and each candidate chunk *together*, catching relevance the two retrievers ranked wrong — but only over ~20 survivors, since it's too slow to run on a whole corpus | — |
| **LLM + citation prompt** | Turns raw chunks into a real answer, and forces every claim to point at `[n]` so it's checkable, not just plausible-sounding | — |

Each stage exists to cover the previous stage's blind spot. That's the
whole design rationale in one table.

---

## Results: does each stage help?

`evaluate.py` runs a 30-question test set (`eval/qa_pairs.json`) over the sample corpus
(five arXiv papers, about 500 chunks) through four setups, so every added stage can be judged on its own:

| Setup | What it is |
|---|---|
| `dense` | Embeddings only (FAISS) |
| `sparse` | BM25 only |
| `fusion` | Dense + BM25 merged with Reciprocal Rank Fusion, no reranker |
| `hybrid` | Fusion + cross-encoder reranker (the full pipeline) |

Each question has an `expected_phrase`, the passage that holds the answer, and a retrieved chunk
counts as a hit only if it contains that phrase. The metrics are **hit-rate@5** and **MRR@5**,
reported overall and by question type:

- `keyword`: the question hinges on an exact term, number or name (12 questions)
- `semantic`: the question is a paraphrase with little word overlap with the answer (10)
- `mixed`: a bit of both (8)

```bash
python evaluate.py
```

**Results are not recorded in this README yet.** An earlier version showed a table of
80% / 60% / 100%; it was not backed by the test set in the repository (one scorable question at the time),
so it was removed. Run `python evaluate.py` to produce real numbers (saved to `eval/results.json`).

### Export data for the interactive demo

```bash
python scripts/export_demo.py --answers   # --answers needs GROQ_API_KEY; omit it to skip LLM answers
```

This replays all 30 questions through the real pipeline and writes `demo_export/demo.json`:
the ranks at every stage (BM25, dense, RRF, cross-encoder), the passages involved, the benchmark
numbers, and optionally the recorded LLM answers. The portfolio demo page is driven by that file.

Limits to keep in mind: 30 questions means one question is about 3 points; the questions were written
by the author, and the corpus is five papers on related topics, so this is a small benchmark, not a
general claim about hybrid search.

---

## Quickstart

```bash
git clone https://github.com/burzin25/docmind.git && cd docmind
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add a free Groq key: console.groq.com/keys

# 1. Get a sample corpus (5 RAG/retrieval papers from arXiv)
python scripts/download_sample_papers.py
#    ...or drop your own PDFs into data/raw/

# 2. Build the hybrid index (embeds + indexes everything once)
python -m src.ingest

# 3. Ask a question
python cli.py "What is retrieval-augmented generation?"

# ...or launch the interactive app
streamlit run app.py
```

---

## What's different from the tutorial version

| | Tutorial notebook | DocMind |
|---|---|---|
| Corpus | 3 hardcoded sentences | Real PDFs, chunked per page with source + page metadata |
| Fusion | Pinecone's proprietary alpha-blend | Explicit Reciprocal Rank Fusion — open, inspectable, swappable |
| Vector store | Pinecone (hosted, needs an account + API key) | FAISS — local, free, no signup |
| Reranking | ✗ | ✅ Cross-encoder reranker |
| Answer generation | ✗ (returns raw chunks) | ✅ LLM answer with forced inline citations |
| Evaluation | ✗ | ✅ Passage-level hit-rate@k and MRR for dense, sparse, fusion and full pipeline, by question type |
| Interface | Notebook cells | CLI + Streamlit app |

---

## Project structure

```
docmind/
├── src/
│   ├── config.py          # paths, model names, retrieval knobs — the one place to tune things
│   ├── text_utils.py       # hand-rolled chunker + BM25 tokenizer (zero extra deps)
│   ├── ingest.py            # PDF → chunks → embeddings → FAISS + BM25   [build the index]
│   ├── retriever.py          # HybridRetriever: dense / sparse / RRF / rerank   [search the index]
│   ├── eval_utils.py          # passage-hit logic and metrics (pure Python)
│   ├── generate.py            # citation-forcing prompt + Groq API call
│   └── rag.py                  # ties retriever + generator into one .ask() call
├── evaluate.py              # hit-rate@k and MRR for dense / sparse / fusion / hybrid, by question type
├── tests/                   # unit tests for chunking, fusion and the eval helpers
├── app.py                    # Streamlit UI
├── cli.py                     # quick terminal queries
├── scripts/
│   ├── download_sample_papers.py    # pulls a ready-to-use arXiv corpus
│   └── export_demo.py               # records every pipeline stage for the portfolio demo
├── eval/
│   └── qa_pairs.json          # 30 test questions with the answer-bearing passage
└── data/raw/                   # your PDFs go here (gitignored)
```

---

## Extending it

- Swap `IndexFlatIP` for `IndexHNSWFlat` / `IndexIVFPQ` once the corpus passes a few hundred thousand chunks — exact search stops scaling before that.
- Replace the keyword-coverage eval proxy with an LLM-judged score (e.g. [`ragas`](https://github.com/explodinggradients/ragas)).
- Add metadata filters (search within one paper only) in the UI.
- Multi-query expansion: generate 2–3 paraphrases of the question, retrieve for each, fuse all of them.
- Stream the LLM's answer token-by-token in the Streamlit app instead of waiting for the full response.

---

<div align="center">
<sub>Built as a hands-on deep dive into hybrid retrieval — BM25, dense embeddings, Reciprocal Rank Fusion, and cross-encoder reranking, end to end.</sub>
</div>
