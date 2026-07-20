"""
retriever.py
------------
Handles semantic document chunking, embedding generation using sentence-transformers,
and similarity search using a local FAISS index.
"""

import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

import hashlib

class FAISSRetriever:
    """
    Retrieves semantic matches from a local FAISS index.
    
    Attributes:
        model_name: The SentenceTransformer model used for embeddings.
        index_dir: Path where the FAISS index and chunk mappings are stored.
        embedding_model: The loaded sentence-transformer instance.
        index: The FAISS IndexFlatIP (Inner Product = Cosine Sim for normalized vectors).
        chunks: List of text chunks corresponding to the vectors.
        data_source: Indicates if the data came from a "default" file or "user" upload.
    """
    def __init__(self, data_path: str = None, document_text: str = None, model_name: str = "all-MiniLM-L6-v2", index_dir: str = "data/faiss_store"):
        self.model_name = model_name
        self.index_dir = index_dir
        
        # Initialize the embedding model
        # all-MiniLM-L6-v2 produces dense vectors of 384 dimensions
        self.embedding_model = SentenceTransformer(self.model_name)
        self.dimension = self.embedding_model.get_sentence_embedding_dimension()
        
        # We use IndexFlatIP for Cosine Similarity (requires normalized vectors)
        # If we didn't normalize, we'd use IndexFlatL2 for Euclidean distance
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks = []
        
        # Create storage directory if it doesn't exist
        os.makedirs(self.index_dir, exist_ok=True)
        
        # Paths for saved data
        self.index_path = os.path.join(self.index_dir, "vector.index")
        self.chunks_path = os.path.join(self.index_dir, "chunks.json")
        
        # STEP 2: DYNAMIC RAG DATA INJECTION
        if document_text:
            self.data_source = "user"
            self.build_index_from_text(document_text)
        else:
            self.data_source = "default"
            # Fallback to default index logic
            if os.path.exists(self.index_path) and os.path.exists(self.chunks_path):
                self.load_index()
            elif data_path and os.path.exists(data_path):
                self.build_index_from_file(data_path)
            else:
                print(f"Warning: FAISS index not found and no valid data_path provided.")

    def _chunk_text(self, text: str, chunk_size: int = 150, overlap: int = 30) -> list[str]:
        """Split text into manageable chunks with overlap."""
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i : i + chunk_size])
            if chunk:
                chunks.append(chunk)
        return chunks

    def build_index_from_text(self, text: str):
        """Breaks dynamic text into chunks, embeds them, and populates FAISS in-memory."""
        print("Building FAISS index from user-provided text...")
        
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        
        self.chunks = []
        for p in paragraphs:
            self.chunks.extend(self._chunk_text(p, chunk_size=150, overlap=30))
            
        if not self.chunks:
            return
            
        embeddings = self.embedding_model.encode(self.chunks, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype='float32')
        self.index.add(embeddings)
        print(f"Index built in memory with {len(self.chunks)} chunks.")

    def build_index_from_file(self, file_path: str):
        """Reads a text file, breaks it into chunks, embeds them, and populates FAISS."""
        print(f"Building FAISS index from {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
            
        # Basic chunking by paragraph for the sample, or word-based
        # We will split by paragraphs for cleaner context, then fallback to word chunking
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        
        self.chunks = []
        for p in paragraphs:
            self.chunks.extend(self._chunk_text(p, chunk_size=100, overlap=20))
            
        if not self.chunks:
            return
            
        # Embed all chunks
        # Bonus: normalize_embeddings=True allows Inner Product to act as Cosine Similarity
        embeddings = self.embedding_model.encode(self.chunks, normalize_embeddings=True)
        
        # Add to FAISS index (requires float32 numpy arrays)
        embeddings = np.array(embeddings, dtype='float32')
        self.index.add(embeddings)
        
        self.save_index()
        print(f"Index built with {len(self.chunks)} chunks.")

    def save_index(self):
        """Save FAISS index and chunk metadata to disk."""
        faiss.write_index(self.index, self.index_path)
        with open(self.chunks_path, 'w', encoding='utf-8') as f:
            json.dump(self.chunks, f)

    def load_index(self):
        """Load FAISS index and chunk metadata from disk."""
        self.index = faiss.read_index(self.index_path)
        with open(self.chunks_path, 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)

    def embed_query(self, query: str) -> np.ndarray:
        """Convert a user query into an embedding vector."""
        # Must normalize query vector as well for cosine similarity
        vector = self.embedding_model.encode([query], normalize_embeddings=True)
        return np.array(vector, dtype='float32')

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> tuple[list[str], list[float]]:
        """
        Perform FAISS similarity search.
        
        Returns:
            list[str]: The top_k most similar text chunks.
            list[float]: The similarity scores (Cosine Similarity, 1.0 is exact match).
        """
        if self.index.ntotal == 0:
            return [], []
            
        # Search the index
        # distances corresponds to the inner product scores (cosine similarities)
        # indices are the positional IDs of the chunks
        distances, indices = self.index.search(query_vector, k=top_k)
        
        retrieved_chunks = []
        scores = []
        
        # Extract the results (unpacking the single query batch [0])
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.chunks):
                retrieved_chunks.append(self.chunks[idx])
                # Convert float32 numpy scalar to standard Python float
                scores.append(float(dist))
                
        return retrieved_chunks, scores
