"""
Debug script to test RAG retrieval directly.
"""

import os
import sys

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.models.config_models import AppConfig
from src.services.rag_service import RAGService

def test_rag_retrieval():
    """Test RAG retrieval for various queries."""
    
    # Load configuration
    config = AppConfig.from_env()
    
    # Initialize RAG service
    rag_service = RAGService(
        config.rag_config,
        config.documents_path
    )
    
    # Initialize the service
    print("Initializing RAG service...")
    if not rag_service.initialize():
        print("Failed to initialize RAG service")
        return
    
    print("RAG service initialized successfully!")
    
    # Test queries
    test_queries = [
        "What is the University of the East?",
        "Where is University of the East located?",
        "Tell me about UE",
        "Who founded the University of the East?",
        "What programs does UE offer?"
    ]
    
    for query in test_queries:
        print(f"\n{'='*50}")
        print(f"Query: {query}")
        print(f"{'='*50}")
        
        # Retrieve context
        result = rag_service.retrieve_context(query, k=3)
        
        print(f"Number of chunks retrieved: {len(result.chunks)}")
        
        if result.chunks:
            for i, chunk in enumerate(result.chunks):
                print(f"\nChunk {i+1}:")
                print(f"Score: {chunk.score}")
                print(f"Content (first 200 chars): {chunk.content[:200]}...")
                print(f"Source: {chunk.source}")
        else:
            print("No chunks retrieved!")
        
        # Get context string
        context_string = rag_service.get_context_string(result.chunks)
        print(f"\nContext string length: {len(context_string)}")
        print(f"Context string (first 300 chars): {context_string[:300]}...")

if __name__ == '__main__':
    test_rag_retrieval()
