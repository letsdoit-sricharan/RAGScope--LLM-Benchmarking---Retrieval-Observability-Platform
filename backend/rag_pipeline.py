"""
rag_pipeline.py
---------------
Core RAG pipeline integrating document chunking, FAISS retrieval, 
Ollama generation, and an active Observability layer.
"""

from typing import List, Dict, Any, Tuple
import os
import sys

# Ensure backend imports work
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ai_models.ollama_interface import run_model
from backend.observability import RAGObserver, format_trace_for_console

from backend.retriever import FAISSRetriever
from backend.failure_detector import FailureDetector


def build_context_prompt(chunks: List[str], query: str) -> str:
    """Combine retrieved chunks into a single formatted prompt context."""
    context_str = "\n\n".join([f"--- Context {i+1} ---\n{chunk}" for i, chunk in enumerate(chunks)])
    
    prompt = (
        "You are a strict question-answering system.\n\n"
        "Use ONLY the information provided in the context below.\n\n"
        "Rules:\n"
        "- Do NOT use any external knowledge\n"
        "- Do NOT add unrelated information\n"
        "- If answer is not found in the context, say:\n"
        "  'I don't have enough information to answer this question.'\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )
    return prompt


def generate_explanation(query: str, top_chunk: str, response: str) -> str:
    """Generate a simple string formatting explanation connecting query, response, and top chunk."""
    if not top_chunk:
        return "No context was retrieved, so the answer relied on the model's internal memory (or failed)."
        
    # Grab the first 1-2 sentences. Splitting by '. ' is a naive but effective way without NLP libs.
    sentences = top_chunk.split('. ')
    preview = ". ".join(sentences[:2])
    if not preview.endswith('.'):
        preview += "."
        
    return f"This answer is generated based on the most relevant retrieved context which explains that: {preview}"


def retrieve_context(query: str, document_text: str = None, top_k: int = 3) -> Dict[str, Any]:
    """
    Performs the embedding and FAISS retrieval part of the pipeline.
    """
    observer = RAGObserver(query=query)
    retriever = FAISSRetriever(data_path="data/sample.txt", document_text=document_text)

    query_vector = retriever.embed_query(query)
    observer.mark_embedding_done()

    retrieved_chunks, scores = retriever.search(query_vector, top_k=top_k)
    observer.mark_retrieval_done(retrieved_chunks, scores)

    formatted_prompt = build_context_prompt(retrieved_chunks, query)
    
    return {
        "chunks": retrieved_chunks,
        "scores": scores,
        "prompt": formatted_prompt,
        "observer": observer, # Pass observer along so timings aren't lost
        "data_source": retriever.data_source
    }


def compute_model_score(confidence_score: float, generation_time: float, response_length: int) -> float:
    """
    Computes a 0-1 benchmark score.
    - Confidence (0-10 scale) converted to 0-1 weight (60%)
    - Speed inverted weight (30%)
    - Length normalized weight (10%)
    """
    # Normalize confidence (0-10 -> 0-1)
    norm_conf = min(max(confidence_score / 10.0, 0.0), 1.0)
    
    # Speed score: 1 over time, capped at 1.0 to prevent division by zero exploding
    norm_speed = min(1.0 / max(generation_time, 0.1), 1.0)
    
    # Length norm: Assume 1000 chars is "good enough" cap for this 10% weight
    norm_len = min(response_length / 1000.0, 1.0)
    
    final_score = (norm_conf * 0.6) + (norm_speed * 0.3) + (norm_len * 0.1)
    return round(final_score, 4)


def run_multi_model(query: str, document_text: str = None) -> Dict[str, Any]:
    """
    Runs the retrieved context against phi3, mistral, and llama3.
    Retrieval happens exactly once.
    """
    models = ["phi3", "mistral", "llama3"]
    
    # Step 1: Retrieve context once
    context_data = retrieve_context(query, document_text)
    
    results = {
        "context": context_data
    }
    
    # Step 2: Run all models on the exact same retrieved context
    for model_name in models:
        # Clone observer timings/state up to the retrieval point
        # to ensure isolated calculation of generation_time for each model
        obs = RAGObserver(query=query)
        obs.retrieved_chunks = context_data["chunks"]
        obs.scores = context_data["scores"]
        obs.start_time = context_data["observer"].start_time
        obs.timings = dict(context_data["observer"].timings)
        obs._last_marker = context_data["observer"]._last_marker
        
        obs.record_prompt(context_data["prompt"])
        
        # Generation
        try:
            response = run_model(model_name=model_name, prompt=context_data["prompt"])
        except Exception as e:
            response = f"Error running model: {str(e)}"
            
        obs.mark_generation_done(response)
        trace = obs.finalize()
        
        # Failure Detection (done individually per model answer)
        detector = FailureDetector(
            query=trace["query"],
            retrieved_chunks=trace["retrieved_chunks"],
            scores=trace["scores"],
            response=trace["response"]
        )
        diagnostics = detector.analyze()
        
        results[model_name] = {
            "answer": trace["response"],
            "confidence": diagnostics.get("confidence", "UNKNOWN"),
            "score": diagnostics.get("confidence_score", 0),
            "timings": trace["timings"],
            "diagnostics": diagnostics,
            "trace": trace,
            # Calculate new score immediately
            "benchmark_score": compute_model_score(
                confidence_score=diagnostics.get("confidence_score", 0),
                generation_time=trace["timings"].get("generation_time", 1.0),
                response_length=trace["lengths"].get("response_chars", 0)
            )
        }
        
    # Step 3: Rank Models
    ranking = []
    for m in models:
        ranking.append((m, results[m]["benchmark_score"]))
    
    # Sort descending
    ranking.sort(key=lambda x: x[1], reverse=True)
    results["ranking"] = ranking
    
    # Step 4: Determine Winners
    try:
        fastest = min(models, key=lambda m: results[m]["timings"]["generation_time"])
        best_conf = max(models, key=lambda m: results[m]["score"])
        overall = ranking[0][0] # highest score
        
        results["winners"] = {
            "fastest": fastest,
            "best_confidence": best_conf,
            "overall": overall
        }
    except Exception as e:
        results["winners"] = {"fastest": "N/A", "best_confidence": "N/A", "overall": "N/A"}
        
    return results


def run_rag_query(query: str, model_name: str = "llama3", top_k: int = 3, document_text: str = None, debug: bool = False) -> Dict[str, Any]:
    # Keeping the original function strictly for backward compatibility
    # It now uses the refactored steps underneath
    context_data = retrieve_context(query, document_text, top_k)
    
    obs = context_data["observer"]
    obs.record_prompt(context_data["prompt"])
    response = run_model(model_name=model_name, prompt=context_data["prompt"])
    obs.mark_generation_done(response)
    trace = obs.finalize()
    
    detector = FailureDetector(
        query=trace["query"],
        retrieved_chunks=trace["retrieved_chunks"],
        scores=trace["scores"],
        response=trace["response"]
    )
    diagnostics = detector.analyze()
    top_evidence = trace["retrieved_chunks"][0] if trace["retrieved_chunks"] else None
    explanation = generate_explanation(query, top_evidence, trace["response"])
    
    if debug:
        print(f"\n[DATA SOURCE]")
        print(f"Using: {'User uploaded data' if context_data['data_source'] == 'user' else 'Default dataset'}")
        format_trace_for_console(trace)
        print(f"\n[5] FAILURE ANALYSIS")
        print(f"  Confidence: {diagnostics['confidence']} (Score: {diagnostics.get('confidence_score', 0):.2f})")
        for issue in diagnostics['issues']:
            print(f"  - {issue}")
            
        stats = diagnostics.get("overlap_stats")
        if stats:
            print(f"\n[Hallucination Check]")
            print(f"  - Overlap ratio: {stats['ratio']:.2f}")
            print(f"  - Unique response words: {stats['unique_response_words']}")
            print(f"  - Common words: {stats['common_words']}")
            
        if top_evidence:
            print(f"\n[6] TOP EVIDENCE")
            print("-" * 40)
            print(top_evidence)
            print("-" * 40)
            
        print(f"\n[7] WHY THIS ANSWER")
        print("-" * 40)
        print(explanation)
        print("-" * 40)
        print("="*60 + "\n")
        
    return {
        "answer": trace["response"],
        "trace": trace,
        "diagnostics": diagnostics,
        "top_evidence": top_evidence,
        "explanation": explanation
    }

if __name__ == "__main__":
    # Test the multi-model trace
    print("Testing multi-model pipeline...")
    res = run_multi_model("Explain how RAG systems use embeddings.")
    print("\nPHI3 ANSWER: ", res["phi3"]["answer"][:100], "...")
    print("MISTRAL SCORE: ", res["mistral"]["score"])
    print("LLAMA3 TIME: ", res["llama3"]["timings"]["generation_time"])