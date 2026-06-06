"""
RAG-Powered Document Q&A System
FastAPI Backend
Author: Rashmitha Vakkapatla
"""

import os
import time
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import shutil
from rag_pipeline import build_rag_system, ask

# ── App Setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG-Powered Document Q&A System",
    description="Ask natural language questions over your documents using RAG.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global State ───────────────────────────────────────────────────────────────
qa_chain = None
loaded_file = None


# ── Request / Response Models ──────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list
    latency_ms: float


class StatusResponse(BaseModel):
    status: str
    loaded_file: Optional[str]
    message: str


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/", response_model=StatusResponse)
def root():
    return {
        "status": "running",
        "loaded_file": loaded_file,
        "message": "RAG Q&A system is live. POST /upload to load a document, then POST /ask to query it."
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF or TXT document to index."""
    global qa_chain, loaded_file

    allowed = [".pdf", ".txt"]
    ext = os.path.splitext(file.filename)[-1].lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Use .pdf or .txt"
        )

    os.makedirs("uploads", exist_ok=True)
    file_path = f"uploads/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        qa_chain = build_rag_system(file_path)
        loaded_file = file.filename
        return {
            "status": "success",
            "message": f"Document '{file.filename}' indexed successfully. You can now query it at /ask"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask", response_model=QueryResponse)
def ask_question(request: QueryRequest):
    """Ask a question over the loaded document."""
    if qa_chain is None:
        raise HTTPException(
            status_code=400,
            detail="No document loaded. Please POST a file to /upload first."
        )
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    start = time.time()
    result = ask(qa_chain, request.question)
    latency = round((time.time() - start) * 1000, 2)

    return {
        "question": result["question"],
        "answer": result["answer"],
        "sources": result["sources"],
        "latency_ms": latency
    }


@app.get("/health")
def health():
    return {"status": "healthy", "document_loaded": qa_chain is not None}
