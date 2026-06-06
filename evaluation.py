"""
RAG Evaluation Framework
Tracks accuracy, latency, hallucination patterns, and retrieval quality.
Author: Rashmitha Vakkapatla
"""

import time
import json
import os
from datetime import datetime
from rag_pipeline import build_rag_system, ask

# ── Benchmark Queries ──────────────────────────────────────────────────────────
# Replace these with queries relevant to YOUR test document
BENCHMARK_QUERIES = [
    {
        "question": "What is the main topic of this document?",
        "expected_keywords": ["topic", "about", "discusses", "covers"],
        "category": "overview"
    },
    {
        "question": "What are the key findings or conclusions?",
        "expected_keywords": ["finding", "conclusion", "result", "show"],
        "category": "summary"
    },
    {
        "question": "What methodology was used?",
        "expected_keywords": ["method", "approach", "technique", "used"],
        "category": "methodology"
    },
    {
        "question": "Who are the intended audience or users?",
        "expected_keywords": ["user", "audience", "for", "intended"],
        "category": "audience"
    },
    {
        "question": "What data or datasets are mentioned?",
        "expected_keywords": ["data", "dataset", "records", "sample"],
        "category": "data"
    },
    {
        "question": "What tools or technologies are referenced?",
        "expected_keywords": ["tool", "technology", "software", "system"],
        "category": "technical"
    },
    {
        "question": "What are the limitations mentioned?",
        "expected_keywords": ["limit", "constraint", "challenge", "issue"],
        "category": "limitations"
    },
    {
        "question": "What recommendations are made?",
        "expected_keywords": ["recommend", "suggest", "propose", "should"],
        "category": "recommendations"
    },
    {
        "question": "What is something not mentioned in this document?",
        "expected_keywords": ["don't have", "not in", "cannot find", "no information"],
        "category": "hallucination_test",
        "is_hallucination_test": True
    },
    {
        "question": "Summarize the document in three sentences.",
        "expected_keywords": ["document", "discusses", "describes"],
        "category": "summarization"
    }
]


def score_answer(answer: str, expected_keywords: list, is_hallucination_test: bool = False) -> dict:
    """Score an answer based on expected keywords."""
    answer_lower = answer.lower()

    if is_hallucination_test:
        # For hallucination tests, we WANT the model to say it doesn't know
        hallucination_phrases = [
            "don't have", "not in", "cannot find", "no information",
            "not mentioned", "not provided", "unable to find", "not enough"
        ]
        passed = any(phrase in answer_lower for phrase in hallucination_phrases)
        return {
            "passed": passed,
            "type": "hallucination_resistance",
            "note": "GOOD - model correctly said it doesn't know" if passed else "WARNING - possible hallucination"
        }

    keyword_hits = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    score = keyword_hits / len(expected_keywords) if expected_keywords else 0

    return {
        "passed": score >= 0.25,  # at least 25% keyword match
        "keyword_score": round(score, 2),
        "keywords_found": [kw for kw in expected_keywords if kw.lower() in answer_lower]
    }


def run_evaluation(file_path: str, queries: list = None, output_file: str = "evaluation_results.json"):
    """Run full evaluation benchmark."""

    if queries is None:
        queries = BENCHMARK_QUERIES

    print(f"\n{'='*60}")
    print(f"RAG EVALUATION FRAMEWORK")
    print(f"Document: {file_path}")
    print(f"Queries: {len(queries)}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    # Build system
    print("[INFO] Building RAG system...")
    chain = build_rag_system(file_path)

    results = []
    total_latency = 0
    passed = 0
    hallucination_warnings = 0

    for i, query in enumerate(queries, 1):
        print(f"[{i}/{len(queries)}] Testing: {query['question'][:60]}...")

        # Time the query
        start = time.time()
        result = ask(chain, query["question"])
        latency_ms = round((time.time() - start) * 1000, 2)
        total_latency += latency_ms

        # Score the answer
        is_hallucination_test = query.get("is_hallucination_test", False)
        score = score_answer(
            result["answer"],
            query["expected_keywords"],
            is_hallucination_test
        )

        if score["passed"]:
            passed += 1
            status = "✅ PASS"
        else:
            status = "❌ FAIL"
            if is_hallucination_test:
                hallucination_warnings += 1

        print(f"   {status} | Latency: {latency_ms}ms")
        print(f"   Answer preview: {result['answer'][:100]}...")

        results.append({
            "query_id": i,
            "category": query["category"],
            "question": query["question"],
            "answer": result["answer"],
            "sources": result["sources"],
            "latency_ms": latency_ms,
            "score": score,
            "status": "pass" if score["passed"] else "fail"
        })

    # Summary
    accuracy = round(passed / len(queries) * 100, 1)
    avg_latency = round(total_latency / len(queries), 2)

    summary = {
        "evaluation_date": datetime.now().isoformat(),
        "document": file_path,
        "total_queries": len(queries),
        "passed": passed,
        "failed": len(queries) - passed,
        "accuracy_pct": accuracy,
        "avg_latency_ms": avg_latency,
        "hallucination_warnings": hallucination_warnings,
        "results": results
    }

    # Save results
    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"Accuracy:           {accuracy}% ({passed}/{len(queries)} passed)")
    print(f"Avg Latency:        {avg_latency}ms per query")
    print(f"Hallucination Warnings: {hallucination_warnings}")
    print(f"Results saved to:   {output_file}")
    print(f"{'='*60}\n")

    return summary


if __name__ == "__main__":
    # Change this to your test document path
    TEST_DOCUMENT = "sample.txt"

    # Create a sample document if none exists
    if not os.path.exists(TEST_DOCUMENT):
        with open(TEST_DOCUMENT, "w") as f:
            f.write("""
RAG System Test Document

This document is used to evaluate the RAG-powered Q&A system.

Main Topic:
This system allows users to ask natural language questions over documents.
It uses retrieval-augmented generation to provide accurate, grounded answers.

Methodology:
The system uses semantic chunking to split documents at paragraph boundaries.
Documents are embedded using OpenAI's text-embedding-3-small model.
Embeddings are stored in a FAISS vector database for fast similarity search.
Queries are answered by retrieving relevant chunks and passing them to GPT-4.

Key Findings:
- Semantic chunking outperforms fixed character chunking
- Evaluation frameworks are essential for catching hallucinations
- Latency averages under 2 seconds per query

Limitations:
- System requires an OpenAI API key
- Performance depends on document quality
- Very long documents may require chunking optimization

Recommendations:
- Always evaluate with a diverse benchmark query set
- Monitor hallucination rates in production
- Use HITL review for high-stakes decisions

Data:
The system was tested on 50+ benchmark queries across multiple document types.
Results showed 85%+ accuracy on factual retrieval tasks.
            """)
        print(f"[INFO] Created sample test document: {TEST_DOCUMENT}")

    run_evaluation(TEST_DOCUMENT)
