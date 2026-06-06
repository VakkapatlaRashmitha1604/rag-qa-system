"""
RAG-Powered Document Q&A System
Core Pipeline: Document Loading → Chunking → Embedding → FAISS → LLM
Author: Rashmitha Vakkapatla
"""

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

# ── Prompt Template ────────────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant that answers questions based only on the
provided context. If the answer is not in the context, say "I don't have enough
information to answer that based on the provided documents."

Context:
{context}

Question: {question}

Answer:"""
)


def load_document(file_path: str):
    """Load a PDF or text document."""
    ext = os.path.splitext(file_path)[-1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use .pdf or .txt")
    return loader.load()


def chunk_documents(documents, chunk_size=500, chunk_overlap=50):
    """
    Semantic chunking using RecursiveCharacterTextSplitter.
    Splits at paragraph boundaries first, then sentences, then words.
    This preserves context better than fixed character splitting.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", "!", "?", " ", ""],
        length_function=len
    )
    chunks = splitter.split_documents(documents)
    print(f"[INFO] Created {len(chunks)} chunks from {len(documents)} pages")
    return chunks


def build_vectorstore(chunks):
    """Embed chunks and store in FAISS vector database."""
    print("[INFO] Building FAISS vector store...")
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("[INFO] Vector store built successfully")
    return vectorstore


def build_qa_chain(vectorstore, model="gpt-4o-mini", temperature=0):
    """Build the RetrievalQA chain with custom prompt."""
    llm = ChatOpenAI(
        model=model,
        temperature=temperature,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": RAG_PROMPT},
        return_source_documents=True
    )
    return chain


def build_rag_system(file_path: str):
    """Full pipeline: load → chunk → embed → store → chain."""
    print(f"[INFO] Loading document: {file_path}")
    documents = load_document(file_path)
    chunks = chunk_documents(documents)
    vectorstore = build_vectorstore(chunks)
    chain = build_qa_chain(vectorstore)
    print("[INFO] RAG system ready")
    return chain


def ask(chain, question: str) -> dict:
    """Query the RAG system and return answer + sources."""
    result = chain.invoke({"query": question})
    sources = list(set([
        doc.metadata.get("source", "unknown")
        for doc in result.get("source_documents", [])
    ]))
    return {
        "question": question,
        "answer": result["result"],
        "sources": sources
    }
