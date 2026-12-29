📄 DocuMind AI — Hybrid RAG & Document Citation Engine

An enterprise-style Hybrid Retrieval-Augmented Generation (RAG) application built with Python, FastAPI, Qdrant, FastEmbed, BM25, Groq API, and Streamlit. It enables users to upload multi-page PDF documents and get accurate, grounded answers with verifiable page-level citations ([Page X]).
🌐 Live Demo: https://documind-ai-b2qvsxczboey5r3d4boy77.streamlit.app/

✨ Key Features

• Hybrid Search with Reciprocal Rank Fusion (RRF): Combines dense semantic search (Qdrant + BAAI/bge-small-en-v1.5) with lexical keyword search (BM25) to capture both conceptual meaning and exact terms/numbers.
• Verifiable Page Citations: Every generated response cites exact source pages ([Page X]) alongside expandable context snippets and relevance scores.
• Anti-Hallucination Grounding: Strict system prompting ensures answers are generated solely from retrieved document chunks.
• Real-Time Query Telemetry: Tracks and displays end-to-end response latency (sec), retrieved chunk count, and active retrieval mode (hybrid, dense, bm25).
• Dual Deployment Architecture: Runs standalone on Streamlit Community Cloud (with per-session isolated Qdrant vector indexes) and includes a FastAPI REST backend + Dockerfile for microservice deployment.

🏗️ System Architecture

Show Code
Download diagram SVG

How Data Flows:

1. Ingestion: Uploaded PDFs are parsed page-by-page, split into overlapping chunks, and indexed simultaneously into Qdrant (dense semantic vectors) and BM25 (sparse keyword tokens).
2. Hybrid Retrieval: Incoming queries run parallel semantic and keyword searches, merged via Reciprocal Rank Fusion (RRF) to surface the most relevant chunks.
3. Grounded Generation: Retrieved chunks and page metadata are passed to Groq (openai/gpt-oss-20b) under strict grounding constraints to produce fast, verifiable [Page X] citations.

🛠️ Tech Stack

• Language: Python 3.10+
• LLM Inference: Groq API (openai/gpt-oss-20b)
• Embeddings & Vector DB: FastEmbed (BAAI/bge-small-en-v1.5), Qdrant (In-Memory)
• Keyword Search: Rank-BM25
• Backend & Frontend: FastAPI, Uvicorn, Pydantic, Streamlit
• Containerization: Docker

📊 Benchmark Evaluation

Evaluated using eval.py (top_k = 3, openai/gpt-oss-20b):

Retrieval Mode	Hit-Rate Accuracy	Average Query Latency
Hybrid (Vector + BM25)
	100% (10/10 Benchmark Smoke Test)	~0.44s

📊 Benchmark EvaluationExport to Sheets
(Run python eval.py --pdf your_doc.pdf --testset qa.json to benchmark custom multi-page PDFs.)

🚀 Local Setup & Run

1. Clone the repository:bash
git clone https://github.com/Deepanshu-tech7/Documind-ai.git
cd Documind-ai
Use code with caution.
2. Install dependencies:bash
pip install -r requirements.txt
Use code with caution.
3. Set up environment variables:
Create a .env file in the root directory:env
GROQ_API_KEY=your_groq_api_key_here
Use code with caution.
4. Run the Streamlit App:bash
streamlit run ui.py
Use code with caution.
5. Run FastAPI Backend (Optional REST API Mode):bash
uvicorn app.main:app --port 8000
Use code with caution.
Open http://localhost:8000/docs for interactive Swagger API documentation.
