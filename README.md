# DocuMind AI

Lightweight Hybrid RAG: FastEmbed + Qdrant (in-memory) dense search and BM25 keyword search,
merged with Reciprocal Rank Fusion, answered by Groq with `[Page X]` citations.

## Setup (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # add your GROQ_API_KEY
```

## Run

```bash
uvicorn app.main:app --port 8000   # terminal 1, API docs at /docs
streamlit run ui.py                # terminal 2, http://localhost:8501
```

## Docker

```bash
docker build -t documind-ai .
docker run --rm --env-file .env -p 127.0.0.1:8000:8000 -p 127.0.0.1:8501:8501 documind-ai
```

## API

| Method | Path      | Body |
|--------|-----------|------|
| GET    | `/health` | none |
| POST   | `/ingest` | multipart `file` (PDF, max 20 MB) |
| POST   | `/query`  | `{"question": "...", "retrieval_mode": "hybrid", "top_k": 4}` |

## Benchmark

```bash
python eval.py --retrieval-only                  # built-in smoke test, no API key
python eval.py --pdf doc.pdf --testset qa.json   # real benchmark
python eval.py --pdf doc.pdf --testset qa.json --mode dense   # baseline
```

`qa.json`: `[{"question": "...", "expected_page": 3}]`

Hit-rate is the share of questions whose expected page is in the top-k chunks. It does not
grade answer quality. The built-in sample is tiny, so do not quote its numbers.

### Results

| Mode   | Document / questions | top_k | Retrieval Hit-Rate (%) | Average Latency (sec) |
|--------|----------------------|-------|------------------------|-----------------------|
| Dense  | _TBD_                | 3     | _TBD_                  | _TBD_                 |
| BM25   | _TBD_                | 3     | _TBD_                  | _TBD_                 |
| Hybrid | _TBD_                | 3     | _TBD_                  | _TBD_                 |

## Notes

- One shared in-memory index: a new upload replaces the previous one, and a restart clears it.
  Run a single Uvicorn worker.
- No authentication or rate limiting. Add both before exposing it beyond your machine.
- Default model is `openai/gpt-oss-20b` (`llama-3.1-8b-instant` was retired by Groq on 2026-08-16).
