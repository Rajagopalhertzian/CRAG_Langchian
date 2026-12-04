# Corrective RAG (CRAG) — LangChain + Groq + Chroma + Tavily

A complete educational implementation of **Corrective Retrieval-Augmented Generation** using Python 3.12.

It includes:
- PDF, DOCX, TXT, and Markdown ingestion
- Recursive chunking and Hugging Face sentence-transformer embeddings
- Persistent Chroma vector database
- Traditional RAG baseline
- CRAG retrieval evaluator with validated structured output
- Correct / Ambiguous / Incorrect routing
- Optional Tavily web fallback and query rewriting
- Evidence-grounded answers with source labels
- CLI, FastAPI service, evaluation runner, and tests

> This is an engineering implementation inspired by the CRAG paper, not a reproduction of its trained retrieval evaluator or its full decompose-then-recompose algorithm. The evaluator here is a Groq LLM using structured output; evidence refinement is deterministic selection + deduplication.

## 1. Architecture

```text
                     ┌───────────────────┐
                     │  User question    │
                     └─────────┬─────────┘
                               │
                     ┌─────────▼─────────┐
                     │ Chroma top-k      │
                     │ local retrieval   │
                     └─────────┬─────────┘
                               │
                    ┌──────────▼──────────┐
                    │ Retrieval evaluator │
                    │ score + class + IDs │
                    └──────────┬──────────┘
                               │
             ┌─────────────────┼─────────────────┐
             │                 │                 │
        Correct           Ambiguous          Incorrect
             │                 │                 │
       Local only       Local + Tavily      Web only
             │                 │                 │
             └─────────────────┼─────────────────┘
                               │
                     ┌─────────▼─────────┐
                     │ Evidence-grounded │
                     │ answer generation │
                     └─────────┬─────────┘
                               │
                     ┌─────────▼─────────┐
                     │ Answer + sources  │
                     │ + execution trace │
                     └───────────────────┘
```

## 2. Requirements

- Python 3.12
- Groq API key
- Tavily API key (optional; needed for web fallback)
- Internet access for model/API calls and first-time embedding download

## 3. Setup

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
```

Edit `.env`:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
GROQ_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_DIR=./storage/chroma
DATA_DIR=./data
TOP_K=5
CORRECT_THRESHOLD=0.75
INCORRECT_THRESHOLD=0.35
ENABLE_WEB_SEARCH=true
```

Do not commit `.env`.

## 4. Add knowledge and index it

Put PDFs, DOCX, TXT, or Markdown files inside `data/`, then:

```bash
crag ingest
```

To rebuild the index from scratch:

```bash
crag ingest --reset
```

The index stores source filename, page where available, document ID, and chunk ID metadata.

## 5. Run

Traditional RAG baseline:

```bash
crag ask "What does the knowledge base say about retrieval evaluation?" --mode rag
```

Corrective RAG:

```bash
crag ask "What happens when local retrieval is insufficient?" --mode crag
```

Disable web search for a local-only CRAG test:

```bash
crag ask "Explain the project architecture" --mode crag --no-web
```

Run the API:

```bash
uvicorn app.api:app --reload
```

Open `http://127.0.0.1:8000/docs`.

Example API request:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is false-Correct?","mode":"crag"}'
```

## 6. Evaluation

Create `evaluation/questions.jsonl` (one JSON object per line):

```json
{"question":"What is false-Correct?","gold_chunk_ids":["optional-chunk-id"],"expected_route":"Correct"}
{"question":"What is the current price of a product not in my corpus?","gold_chunk_ids":[],"expected_route":"Incorrect"}
```

Run:

```bash
crag evaluate evaluation/questions.jsonl --mode crag
```

The runner records actual outputs, route labels, retrieval metrics when gold chunk IDs are provided, and latency. It does **not** invent answer quality scores. Human-review answer correctness, faithfulness, relevance, completeness, and citation correctness.

## 7. Metrics

- Precision@K: relevant retrieved chunks / retrieved chunks
- Recall@K: relevant retrieved chunks / gold relevant chunks
- MRR: reciprocal rank of first relevant chunk
- HitRate@K: 1 if any gold chunk is retrieved, otherwise 0
- Routing: accuracy, per-class precision/recall/F1, confusion matrix, false-Correct count (when expected labels are provided)
- Runtime: retrieval, evaluator, web, generation, and total latency

Use a labelled development set to calibrate thresholds; keep a held-out test set untouched. Monitor false-Correct predictions carefully.

## 8. Project layout

```text
crag_langchain_project/
├── app/
│   ├── __init__.py
│   ├── api.py
│   ├── cli.py
│   ├── config.py
│   ├── evaluation.py
│   ├── ingestion.py
│   ├── llm.py
│   ├── pipeline.py
│   ├── prompts.py
│   ├── retrieval.py
│   ├── schemas.py
│   └── web_search.py
├── data/
├── evaluation/
├── scripts/
├── tests/
├── .env.example
├── .gitignore
└── pyproject.toml
```

## 9. Important implementation notes

1. The evaluator returns useful chunk IDs, but the pipeline validates every returned ID against the retrieved set before using it.
2. `Correct` requires both the Correct label and score at/above the high threshold.
3. `Incorrect` or a score at/below the low threshold routes to web-only.
4. Remaining cases route to local + web.
5. If Tavily is missing or fails, the trace reports the failure; it never claims web search succeeded.
6. Web search snippets are weaker evidence than fetched and verified source pages. Treat them accordingly.
7. Retrieved content is untrusted input. Production deployments should add prompt-injection controls, source trust/freshness checks, authentication, tenant isolation, upload scanning, rate limiting, and claim-to-citation verification.

## 10. Research reference

Yan, Shi-Qi, Jia-Chen Gu, Yun Zhu, and Zhen-Hua Ling. “Corrective Retrieval Augmented Generation.” arXiv:2401.15884, 2024. https://arxiv.org/abs/2401.15884

The project follows the supplied study guide's distinction between the paper's trained lightweight evaluator and this repository's prompted LLM evaluator.
