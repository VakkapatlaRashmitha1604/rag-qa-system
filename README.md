# RAG-Powered Document Q&A System

An end-to-end **Retrieval-Augmented Generation (RAG)** system that lets you ask natural language questions over your own documents and get accurate, grounded answers — not hallucinated ones.

Built with LangChain, FAISS, OpenAI API, Anthropic API, FastAPI, and Docker. Deployed on AWS.

---

## The Problem

Searching through large document collections manually is slow and inconsistent. Two people asking the same question get different answers depending on where they happen to look first. That's not a retrieval problem — it's a **trust problem**.

This system fixes it by grounding every answer in the actual documents.

---

## Architecture

```
User Query
    │
    ▼
[Query Embedding]        ← OpenAI text-embedding-3-small
    │
    ▼
[FAISS Vector Search]    ← Finds top-4 semantically similar chunks
    │
    ▼
[Retrieved Passages]     ← Real content from your documents
    │
    ▼
[LLM (GPT-4 / Claude)]  ← Generates grounded answer
    │
    ▼
Answer + Sources
```

**Document Ingestion Pipeline:**
```
PDF/TXT File
    │
    ▼
[Document Loader]        ← PyPDF / TextLoader
    │
    ▼
[Semantic Chunking]      ← RecursiveCharacterTextSplitter
    │                       Splits at: paragraphs → sentences → words
    ▼
[Embedding]              ← OpenAI text-embedding-3-small
    │
    ▼
[FAISS Index]            ← Stored locally for fast similarity search
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | OpenAI GPT-4o-mini / Anthropic Claude |
| Orchestration | LangChain, LangGraph |
| Vector Store | FAISS |
| Embeddings | OpenAI text-embedding-3-small |
| Backend | FastAPI |
| Containerization | Docker |
| Cloud | AWS EC2 + S3 |
| AI Coding Assistant | Cursor, Claude Code |

---

## Setup and Installation

### 1. Clone the repository
```bash
git clone https://github.com/VakkapatlaRashmitha1604/rag-qa-system.git
cd rag-qa-system
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up environment variables
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 4. Run locally
```bash
uvicorn app:app --reload
```

### 5. Run with Docker
```bash
docker build -t rag-qa-system .
docker run -p 8000:8000 --env-file .env rag-qa-system
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | System status |
| GET | `/health` | Health check |
| POST | `/upload` | Upload a PDF or TXT document |
| POST | `/ask` | Ask a question over the loaded document |

### Example Usage

**Upload a document:**
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@your_document.pdf"
```

**Ask a question:**
```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key findings?"}'
```

**Response:**
```json
{
  "question": "What are the key findings?",
  "answer": "The key findings include...",
  "sources": ["your_document.pdf"],
  "latency_ms": 1243.5
}
```

---

## Evaluation Framework

Run the evaluation benchmark to measure system performance:

```bash
python evaluation.py
```

Tracks across 50+ benchmark queries:
- ✅ **Answer accuracy** — keyword matching against expected outputs
- ⚡ **Latency** — average ms per query
- 🧠 **Hallucination resistance** — does the model correctly say "I don't know"?
- 📄 **Source attribution** — are answers grounded in real document passages?

---

## What I Learned

### What worked:
- **Semantic chunking** dramatically outperformed fixed character chunking — splitting at paragraph boundaries preserves context
- **Evaluation first** — building the benchmark framework early caught problems before they compounded
- **Low temperature (0)** — critical for factual retrieval tasks; higher temperature increases hallucination

### What failed:
- **Fixed character chunking** — my first approach cut mid-sentence, destroyed context, and significantly hurt retrieval quality. Had to rebuild the entire FAISS index from scratch
- **Keyword fallback retrieval** — added a keyword-based fallback layer thinking it would help edge cases. It added latency without improving accuracy. Removed after two iterations

---

## Project Structure

```
rag-qa-system/
├── app.py              # FastAPI backend
├── rag_pipeline.py     # Core RAG logic
├── evaluation.py       # Benchmark evaluation framework
├── requirements.txt    # Dependencies
├── Dockerfile          # Container configuration
├── .env.example        # Environment variables template
├── .gitignore
└── README.md
```

---

## Author

**Rashmitha Vakkapatla**
MS Data Science, University of Maryland (4.0 GPA)

- GitHub: [VakkapatlaRashmitha1604](https://github.com/VakkapatlaRashmitha1604)
- LinkedIn: [linkedin.com/in/vakkapatla-rashmitha](https://linkedin.com/in/vakkapatla-rashmitha-46a759247)
- Email: rashmithav1604@gmail.com
