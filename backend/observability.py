"""
observability.py
----------------
Provides timing, debugging, and trace functionality for the RAG pipeline.
Helps expose retrieved chunks, similarity scores, generated prompts, and latencies.
"""

import time
from typing import List, Dict, Any, Optional

class RAGObserver:
    """
    Collects observability metrics and trace information for a single query.
    """
    def __init__(self, query: str):
        self.query = query
        self.retrieved_chunks: List[str] = []
        self.scores: List[float] = []
        self.prompt_sent: str = ""
        self.final_response: str = ""
        
        # Timing (seconds)
        self.start_time = time.perf_counter()
        self.timings = {
            "embedding_time": 0.0,
            "retrieval_time": 0.0,
            "generation_time": 0.0,
            "total_time": 0.0
        }
        
        # Internal markers
        self._last_marker = self.start_time

    def mark_embedding_done(self):
        """Record how long embedding generation took."""
        now = time.perf_counter()
        self.timings["embedding_time"] = round(now - self._last_marker, 4)
        self._last_marker = now

    def mark_retrieval_done(self, chunks: List[str], scores: List[float]):
        """Record retrieval time and the results retrieved."""
        now = time.perf_counter()
        self.timings["retrieval_time"] = round(now - self._last_marker, 4)
        self.retrieved_chunks = chunks
        self.scores = scores
        self._last_marker = now

    def record_prompt(self, prompt: str):
        """Record the exact prompt sent to the LLM."""
        self.prompt_sent = prompt

    def mark_generation_done(self, response: str):
        """Record model generation time and the final response."""
        now = time.perf_counter()
        self.timings["generation_time"] = round(now - self._last_marker, 4)
        self.final_response = response
        self._last_marker = now

    def finalize(self) -> Dict[str, Any]:
        """Stop total timer and return the full trace object."""
        self.timings["total_time"] = round(time.perf_counter() - self.start_time, 4)
        
        # Approximate tokens/lengths
        context_length_chars = sum(len(c) for c in self.retrieved_chunks)
        response_length_chars = len(self.final_response)
        
        return {
            "query": self.query,
            "retrieved_chunks": self.retrieved_chunks,
            "scores": self.scores,
            "prompt": self.prompt_sent,
            "response": self.final_response,
            "timings": self.timings,
            "lengths": {
                "context_chars": context_length_chars,
                "response_chars": response_length_chars,
                "context_approx_tokens": context_length_chars // 4,
                "response_approx_tokens": response_length_chars // 4,
            }
        }

def format_trace_for_console(trace: Dict[str, Any]):
    """
    Format and print the observability trace for debugging.
    Highlights ranking, timing breakdown, and the exact prompt.
    """
    print("\n" + "="*60)
    print("[RAG TRACE] OBSERVABILITY DATA")
    print("="*60)
    
    # 1. RETRIEVAL VISIBILITY
    print(f"\n[1] RETRIEVAL (Query: '{trace['query']}')")
    for i, (chunk, score) in enumerate(zip(trace["retrieved_chunks"], trace["scores"])):
        rank = ""
        if i == 0:
            rank = "[MOST RELEVANT] "
        
        preview = chunk[:100].replace('\n', ' ') + "..." if len(chunk) > 100 else chunk
        print(f"  {i+1}. {rank}Score: {score:.4f} | Chunk: {preview}")

    # 2. PROMPT LOGGING
    print(f"\n[2] EXACT PROMPT SENT TO MODEL")
    print("-" * 40)
    print(trace["prompt"])
    print("-" * 40)
    
    # 3. TIMING BREAKDOWN
    t = trace["timings"]
    print(f"\n[3] TIMING BREAKDOWN")
    print(f"  Embedding : {t['embedding_time']:.4f} s")
    print(f"  Retrieval : {t['retrieval_time']:.4f} s")
    print(f"  Generation: {t['generation_time']:.4f} s")
    print(f"  Total     : {t['total_time']:.4f} s")
    
    # 4. TOKEN/LENGTH INFO
    l = trace["lengths"]
    print(f"\n[4] LENGTH INFO")
    print(f"  Context : {l['context_chars']} chars (~{l['context_approx_tokens']} tokens)")
    print(f"  Response: {l['response_chars']} chars (~{l['response_approx_tokens']} tokens)")
    print("="*60 + "\n")
