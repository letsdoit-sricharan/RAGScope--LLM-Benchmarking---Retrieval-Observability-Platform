from backend.rag_pipeline import run_rag_query

queries = [
    "What is RAG?",
    "Explain embeddings",
    "What are vector databases?",
    "What is cricket?"   # random test
]

for q in queries:
    print("\n" + "="*50)
    print("Query:", q)
    print("="*50)
    
    result = run_rag_query(query=q, debug=True)
    
    print("\nFinal Answer:\n", result["answer"])
