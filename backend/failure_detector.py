"""
failure_detector.py
-------------------
Automatically detects issues in the RAG pipeline by analyzing retrieval scores,
query-context overlap, and potential hallucination.
"""

import re
from typing import List, Dict, Any

class FailureDetector:
    """
    Evaluates a RAG trace for retrieval relevance and hallucination.
    """
    def __init__(self, query: str, retrieved_chunks: List[str], scores: List[float], response: str):
        self.query = query
        self.retrieved_chunks = retrieved_chunks
        self.scores = scores
        self.response = response
        self.issues = []
        
    STOPWORDS = {
        "the", "is", "a", "an", "and", "or", "to", "of", "in", "on",
        "for", "with", "as", "by", "at", "from", "that", "this"
    }
        
    def _extract_words(self, text: str) -> set:
        """Helper to extract lowercase alphabetical words from text, removing simple stop words.
        Removing stopwords improves hallucination detection accuracy by preventing common structural
        words from artificially inflating the overlap ratio between the response and context."""
        words = set(re.findall(r'\b[a-z]+\b', text.lower()))
        return words - self.STOPWORDS

    def analyze(self) -> Dict[str, Any]:
        """Runs rule-based checks to detect failures."""
        self.issues = []
        
        # Guard against empty retrieval
        if not self.scores or not self.retrieved_chunks:
            self.issues.append("No context retrieved")
            return {"issues": self.issues, "confidence": "LOW"}

        # A) RETRIEVAL FAILURE
        # If the highest similarity score is very low, the retrieval likely failed
        if max(self.scores) < 0.3:
            self.issues.append("Low retrieval relevance")

        # B) LOW CONFIDENCE
        # If the top 2 scores are very close, the retriever was uncertain
        if len(self.scores) >= 2:
            if (self.scores[0] - self.scores[1]) < 0.05:
                self.issues.append("Model uncertain (similar chunk scores)")

        # C) HALLUCINATION DETECTION
        # Check if the response contains many words not found in the chunks
        overlap_stats = None
        response_words = self._extract_words(self.response)
        if response_words:
            chunk_words = set()
            for chunk in self.retrieved_chunks:
                chunk_words.update(self._extract_words(chunk))
                
            overlap = response_words.intersection(chunk_words)
            overlap_ratio = len(overlap) / len(response_words)
            
            overlap_stats = {
                "ratio": overlap_ratio,
                "unique_response_words": len(response_words),
                "common_words": len(overlap)
            }
            
            # Simple threshold check: if less than 30% of response words came from context
            if overlap_ratio < 0.3:
                self.issues.append("Possible hallucination")

        # D) QUERY-CHUNK MISMATCH
        # If the user's main query keywords aren't in the top retrieved chunk
        query_words = self._extract_words(self.query)
        if query_words:
            top_chunk_words = self._extract_words(self.retrieved_chunks[0])
            # If the intersection is completely empty, it is totally mismatched
            if not query_words.intersection(top_chunk_words):
                self.issues.append("Retrieved content may not match query")

        # 5. CONFIDENCE RULES
        num_issues = len(self.issues)
        if num_issues == 0:
            confidence = "HIGH"
        elif num_issues == 1:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"
            
        # Add a numerical confidence score
        max_score = max(self.scores) if self.scores else 0.0
        confidence_score = max_score - (0.2 * num_issues)
        confidence_score = max(0.0, min(1.0, confidence_score))  # Clamp between 0 and 1

        return {
            "issues": self.issues,
            "confidence": confidence,
            "confidence_score": round(confidence_score, 4),
            "overlap_stats": overlap_stats
        }
