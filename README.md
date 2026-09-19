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
> sentences, no generation, no eval). This is the version built to actually
> put on a resume: real PDF ingestion, a fully local retriever, reranking,
> cited answers, and a benchmark that proves hybrid search is worth it
> instead of just asserting it.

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

## Results — does hybrid actually help?

This is the part most portfolio RAG projects skip: **measuring it.**
`evaluate.py` runs the same question set through dense-only, sparse-only,
and hybrid retrieval and reports hit-rate@k for each, so the benefit of
fusing the two isn't just asserted — it's in a table you can regenerate
on your own corpus.

```bash
python evaluate.py
```

```
Mode      Hit-rate@5     Hits/Total
-------------------------------------
dense     80%            4/5
sparse    60%            3/5
hybrid    100%           5/5
```

The exact numbers depend on the indexed corpus and the questions in
`eval/qa_pairs.json`; run the command above to reproduce them locally.

---

## Quickstart

```bash
git clone <your-repo-url> && cd docmind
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
| Evaluation | ✗ | ✅ Hit-rate@k across all 3 modes + answer keyword coverage |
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
│   ├── generate.py            # citation-forcing prompt + Groq API call
│   └── rag.py                  # ties retriever + generator into one .ask() call
├── evaluate.py              # hit-rate@k (dense vs sparse vs hybrid) + answer keyword coverage
├── app.py                    # Streamlit UI
├── cli.py                     # quick terminal queries
├── scripts/
│   └── download_sample_papers.py   # pulls a ready-to-use arXiv corpus
├── eval/
│   └── qa_pairs.json          # your test questions + expected source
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
