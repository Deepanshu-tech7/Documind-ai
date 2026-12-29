# 📄 DocuMind AI — Hybrid RAG & Document Intelligence Engine

**Ask questions. Retrieve relevant information. Get grounded answers with page-level citations.**

DocuMind AI is a document intelligence application powered by **Hybrid Retrieval-Augmented Generation (RAG)**. It combines semantic vector search and keyword-based retrieval to deliver relevant, context-aware answers from uploaded PDF documents.

Built using Python, FastAPI, Qdrant, FastEmbed, BM25, Groq LLM and Streamlit, the system focuses on accurate information retrieval, transparent source attribution and reducing LLM hallucinations through context-grounded generation.

\<p align="center">   \<a href="[https://documind-ai-b2qvsxczboey5r3d4boy77.streamlit.app/](https://documind-ai-b2qvsxczboey5r3d4boy77.streamlit.app/)">     🚀 Live Demo   \</a>   \&nbsp; | \&nbsp;   \<a href="[https://github.com/Deepanshu-tech7/Documind-ai](https://github.com/Deepanshu-tech7/Documind-ai)">     💻 GitHub Repository   \</a> \</p>

---

## ✨ Key Features

- **Hybrid Retrieval System:** Combines dense semantic search using Qdrant with sparse keyword retrieval using BM25.
- **Reciprocal Rank Fusion (RRF):** Merges multiple retrieval rankings to improve relevant document retrieval.
- **Page-Level Citations:** Generates answers with verifiable PDF page references such as `[Page 3]`.
- **Context-Grounded Generation:** Uses retrieved document chunks as context and instructs the LLM not to answer beyond the provided information.
- **Multiple Retrieval Modes:** Supports Hybrid, Dense and BM25 retrieval.
- **Customizable Retrieval:** Configure the number of document chunks retrieved using Top-K.
- **Query Telemetry:** Displays response latency, retrieved chunk count and active retrieval mode.
- **REST API Backend:** Exposes document ingestion, querying and health-check endpoints through FastAPI.
- **Interactive UI:** Upload PDFs and interact with documents through a Streamlit chat interface.
- **Session-Isolated Indexing:** Provides separate in-memory document indexes for Streamlit sessions.
- **Docker Support:** Includes a Dockerfile for containerized deployment.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[PDF Upload] --> B[PDF Text Extraction]
    B --> C[Text Chunking]
    C --> D[Overlapping Chunks]
    D --> E[FastEmbed]
    D --> F[BM25 Tokenization]
    E --> G[Qdrant Vector Database]
    F --> H[BM25 Index]

    I[User Question] --> J[Query Processing]
    J --> K[Dense Semantic Search]
    J --> L[BM25 Keyword Search]

    G --> K
    H --> L

    K --> M[Reciprocal Rank Fusion]
    L --> M

    M --> N[Top-K Relevant Chunks]
    N --> O[Groq LLM]
    O --> P[Grounded Answer]
    P --> Q[Page-Level Citations]
```

### How It Works

**1. Document Ingestion**

- Upload a PDF document.
- Extract text page by page using PyPDF.
- Divide extracted text into overlapping chunks.
- Generate embeddings using FastEmbed.
- Store vector representations in Qdrant.
- Build a BM25 index for keyword-based retrieval.

**2. Hybrid Retrieval**

When a user submits a question:

- Dense retrieval finds semantically similar document chunks.
- BM25 retrieves chunks based on keyword relevance.
- Reciprocal Rank Fusion combines both rankings.
- The system selects the most relevant Top-K chunks.

**3. Grounded Answer Generation**

- Retrieved chunks and their page metadata are passed to the Groq LLM.
- The LLM generates answers using the supplied context.
- Responses include page-level citations.
- If the retrieved context does not contain the answer, the model is instructed to say so.

---

## 🛠️ Technology Stack

| Category             | Technologies           |
| -------------------- | ---------------------- |
| Programming Language | Python                 |
| LLM Inference        | Groq API               |
| LLM Model            | openai/gpt-oss-20b     |
| Embedding Model      | BAAI/bge-small-en-v1.5 |
| Vector Database      | Qdrant                 |
| Keyword Retrieval    | BM25                   |
| Ranking Algorithm    | Reciprocal Rank Fusion |
| PDF Processing       | PyPDF                  |
| Backend              | FastAPI                |
| Frontend             | Streamlit              |
| Data Validation      | Pydantic               |
| API Server           | Uvicorn                |
| Containerization     | Docker                 |

---

## 📊 Retrieval Evaluation

DocuMind AI includes a custom evaluation script (`eval.py`) to measure retrieval performance and query latency.

### Initial Benchmark Results

| Metric                | Result                |
| --------------------- | --------------------- |
| Retrieval Strategy    | Hybrid (Dense + BM25) |
| Top-K                 | 3                     |
| Retrieval Hit Rate    | 100%                  |
| Successful Queries    | 10/10                 |
| Average Query Latency | \~0.44 seconds        |

**Benchmark Note:** These results represent an initial 10-question synthetic benchmark smoke test. They should not be interpreted as production-level accuracy guarantees.

### Run Your Own Evaluation

```bash
python eval.py
```

Evaluate using a custom PDF and JSON test set:

```bash
python eval.py --pdf your_doc.pdf --testset qa.json
```

Example `qa.json`:

```json
[
  {
    "question": "What is the company leave policy?",
    "expected_page": 3
  },
  {
    "question": "What is the minimum password length?",
    "expected_page": 5
  }
]
```

For retrieval-only evaluation:

```bash
python eval.py --pdf your_doc.pdf --testset qa.json --retrieval-only
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Groq API Key
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Deepanshu-tech7/Documind-ai.git

cd Documind-ai
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
EMBED_MODEL=BAAI/bge-small-en-v1.5
```

### 4. Run the Streamlit Application

```bash
streamlit run ui.py
```

Open the application in your browser:

```text
http://localhost:8501
```

### 5. Run the FastAPI Backend

```bash
uvicorn app.main:app --reload --port 8000
```

Access interactive API documentation:

```text
http://localhost:8000/docs
```

---

## 🔌 REST API Endpoints

| Method | Endpoint  | Description                              |
| ------ | --------- | ---------------------------------------- |
| GET    | `/health` | Check backend health                     |
| POST   | `/ingest` | Upload and index a PDF                   |
| POST   | `/query`  | Ask questions about the indexed document |

### Example Query Request

```json
{
  "question": "What is the document about?",
  "retrieval_mode": "hybrid",
  "top_k": 4
}
```

Supported retrieval modes:

- `hybrid`
- `dense`
- `bm25`

---

## 🐳 Docker Deployment

Build the Docker image:

```bash
docker build -t documind-ai .
```

Run the container:

```bash
docker run -p 8000:8000 -p 8501:8501 \
  -e GROQ_API_KEY=your_groq_api_key \
  documind-ai
```

Access:

- Streamlit: `http://localhost:8501`
- FastAPI: `http://localhost:8000/docs`

---

## 📁 Project Structure

```text
Documind-ai/
│
├── app/
│   ├── main.py          # FastAPI application
│   ├── rag_engine.py    # Core RAG and retrieval logic
│   └── schemas.py       # Pydantic request/response models
│
├── ui.py                # Streamlit interface
├── eval.py              # Retrieval evaluation
├── requirements.txt     # Project dependencies
├── Dockerfile           # Docker configuration
├── .gitignore
└── README.md
```

---

## ⚙️ Current Limitations

- Supports text-extractable PDF documents; scanned PDFs require OCR preprocessing.
- Maximum PDF upload size is 20 MB.
- Uses an in-memory Qdrant index, so indexed documents are not persistent across application restarts.
- The current RAG engine works with one indexed document per engine instance.
- Answer quality depends on document extraction, retrieval relevance and LLM generation.

---

## 🔮 Future Improvements

- [ ] OCR support for scanned PDF documents.
- [ ] Persistent vector storage.
- [ ] Multi-document knowledge bases.
- [ ] Advanced reranking models.
- [ ] Conversation memory and contextual follow-up questions.
- [ ] Authentication and user management.
- [ ] Expanded evaluation using Recall\@K, Precision\@K and MRR.
- [ ] Production monitoring and observability.

---

## 👨‍💻 Author

**Deepanshu Garkoti**

B.Tech — Artificial Intelligence & Machine Learning

- GitHub: [@Deepanshu-tech7](https://github.com/Deepanshu-tech7)
- LinkedIn: [Deepanshu Garkoti](https://www.linkedin.com/in/deepanshugarkoti/)

---

\<p align="center">
&#x20; \<b>DocuMind AI — Making Document Intelligence More Reliable, Transparent and Accessible.\</b>
\</p>
