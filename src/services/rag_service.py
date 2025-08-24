"""
RAG (Retrieval-Augmented Generation) service for CASSIE.
"""

import os
import json
import time
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

from ..models.chat_models import DocumentChunk, QueryResult
from ..models.config_models import RAGConfig
from ..services.document_service import DocumentService
from ..utils.text_processing import expand_query, extract_keywords, calculate_similarity
from ..utils.file_utils import ensure_directory_exists, list_files_with_extension
from ..utils.logging_utils import PerformanceLogger

logger = logging.getLogger(__name__)


class RAGService:
    """Enhanced Retrieval-Augmented Generation service."""
    
    def __init__(self, config: RAGConfig, documents_path: str):
        """
        Initialize the RAG service.
        
        Args:
            config: RAG configuration
            documents_path: Path to documents directory
        """
        self.config = config
        self.documents_path = documents_path
        self.document_service = DocumentService(config)
        
        # Initialize components
        self.embeddings: Optional[HuggingFaceEmbeddings] = None
        self.vector_store: Optional[FAISS] = None
        self.document_chunks: List[DocumentChunk] = []
        
        # Performance tracking
        self.retrieval_stats = {
            "total_queries": 0,
            "average_retrieval_time": 0.0,
            "cache_hits": 0
        }
        
        # Simple cache for frequent queries
        self.query_cache: Dict[str, QueryResult] = {}
        
    def initialize(self, force_rebuild: bool = False) -> bool:
        """
        Initialize embeddings and vector store.
        
        Args:
            force_rebuild: Whether to force rebuilding the vector store
            
        Returns:
            True if initialization successful
        """
        try:
            with PerformanceLogger(logger, "RAG service initialization"):
                # Initialize embeddings
                self._initialize_embeddings()
                
                # Check if we need to rebuild (new documents or force rebuild)
                should_rebuild = force_rebuild or self._should_rebuild_index()
                
                if not should_rebuild and self._load_existing_vector_store():
                    logger.info("Loaded existing vector store")
                else:
                    logger.info("Building new vector store (documents changed or force rebuild)")
                    self._build_vector_store()
                
                logger.info(f"RAG service initialized with {len(self.document_chunks)} chunks")
                return True
                
        except Exception as e:
            logger.error(f"Failed to initialize RAG service: {e}")
            return False
    
    def _initialize_embeddings(self) -> None:
        """Initialize the embedding model."""
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.config.embedding_model,
                model_kwargs={'device': 'cpu'},  # Use CPU for compatibility
                encode_kwargs={'normalize_embeddings': True}
            )
            logger.info(f"Initialized embeddings with model: {self.config.embedding_model}")
            
        except Exception as e:
            logger.error(f"Failed to initialize embeddings: {e}")
            raise
    
    def _build_vector_store(self) -> None:
        """Build the vector store from documents."""
        try:
            # Load and process documents
            self.document_chunks = self.document_service.load_documents_from_directory(
                self.documents_path
            )
            
            if not self.document_chunks:
                logger.warning("No documents found to build vector store")
                return
            
            # Convert to LangChain Document format for FAISS
            documents = []
            for i, chunk in enumerate(self.document_chunks):
                doc = Document(
                    page_content=chunk.content,
                    metadata={
                        "chunk_id": chunk.chunk_id or str(i),
                        "source": chunk.source,
                        "page_number": chunk.page_number,
                        **(chunk.metadata or {})
                    }
                )
                documents.append(doc)
            
            # Create vector store
            with PerformanceLogger(logger, "Vector store creation"):
                self.vector_store = FAISS.from_documents(documents, self.embeddings)
            
            # Save vector store
            self._save_vector_store()
            
            logger.info(f"Built vector store with {len(documents)} documents")
            
        except Exception as e:
            logger.error(f"Failed to build vector store: {e}")
            raise
    
    def _load_existing_vector_store(self) -> bool:
        """
        Load existing vector store if available.
        
        Returns:
            True if loaded successfully
        """
        try:
            vector_store_path = self.config.vector_store_path
            
            if not os.path.exists(vector_store_path):
                return False
            
            # Load vector store
            self.vector_store = FAISS.load_local(
                vector_store_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            
            # Load document chunks
            chunks_file = os.path.join(vector_store_path, "chunks.json")
            self.document_chunks = self.document_service.load_processed_documents(chunks_file)
            
            return len(self.document_chunks) > 0
            
        except Exception as e:
            logger.warning(f"Failed to load existing vector store: {e}")
            return False
    
    def _save_vector_store(self) -> None:
        """Save vector store to disk."""
        try:
            ensure_directory_exists(self.config.vector_store_path)
            
            # Save FAISS index
            self.vector_store.save_local(self.config.vector_store_path)
            
            # Save document chunks with modification times
            chunks_file = os.path.join(self.config.vector_store_path, "chunks.json")
            
            # Get current document modification times
            doc_times = self._get_document_modification_times()
            
            # Save chunks with document times
            self.document_service.save_processed_documents_with_times(
                self.document_chunks, 
                chunks_file, 
                doc_times
            )
            
            logger.info(f"Saved vector store to {self.config.vector_store_path}")
            
        except Exception as e:
            logger.error(f"Failed to save vector store: {e}")
    
    def retrieve_context(
        self,
        query: str,
        k: Optional[int] = None,
        enable_reranking: bool = True,
        enable_query_expansion: bool = True
    ) -> QueryResult:
        """
        Retrieve relevant context for a query using enhanced RAG techniques.
        
        Args:
            query: User query
            k: Number of chunks to retrieve (defaults to config value)
            enable_reranking: Whether to rerank results
            enable_query_expansion: Whether to expand the query
            
        Returns:
            QueryResult with retrieved chunks
        """
        if not self.vector_store:
            raise RuntimeError("Vector store not initialized")
        
        start_time = time.time()
        k = k or self.config.top_k_retrieval
        
        # Check cache first
        cache_key = f"{query}_{k}"
        if cache_key in self.query_cache:
            self.retrieval_stats["cache_hits"] += 1
            logger.debug(f"Cache hit for query: {query[:50]}...")
            return self.query_cache[cache_key]
        
        try:
            with PerformanceLogger(logger, f"Context retrieval for: {query[:50]}..."):
                # Step 1: Query expansion
                if enable_query_expansion and self.config.enable_query_expansion:
                    expanded_terms = expand_query(query)
                    expanded_query = " ".join(expanded_terms)
                    logger.debug(f"Expanded query: {expanded_query[:100]}...")
                else:
                    expanded_query = query
                
                # Step 2: Vector similarity search
                raw_results = self.vector_store.similarity_search_with_score(
                    expanded_query,
                    k=min(k * 2, 20)  # Get more candidates for reranking
                )
                
                # Step 3: Filter by similarity threshold and handle FAISS results
                filtered_results = []
                for doc, score in raw_results:
                    # FAISS returns similarity scores (higher = more similar)
                    # Convert to distance score (lower = more similar) for consistency
                    if isinstance(score, (int, float, np.floating, np.integer)):
                        # Normalize score to 0-1 range where 1 is most similar
                        normalized_score = max(0.0, min(1.0, float(score)))
                        if normalized_score >= self.config.similarity_threshold:
                            filtered_results.append((doc, normalized_score))
                    else:
                        # Handle unexpected score format
                        logger.warning(f"Unexpected score format: {type(score)} - {score}")
                        filtered_results.append((doc, 0.5))  # Default score
                
                # Step 4: Convert to DocumentChunk objects
                chunks = []
                for doc, score in filtered_results:
                    # Find corresponding chunk
                    chunk_id = doc.metadata.get("chunk_id")
                    original_chunk = next(
                        (c for c in self.document_chunks if c.chunk_id == chunk_id),
                        None
                    )
                    
                    if original_chunk:
                        chunk = DocumentChunk(
                            content=original_chunk.content,
                            source=original_chunk.source,
                            page_number=original_chunk.page_number,
                            chunk_id=original_chunk.chunk_id,
                            metadata=original_chunk.metadata,
                            score=float(score)
                        )
                        chunks.append(chunk)
                
                # Step 5: Reranking (if enabled)
                if enable_reranking and self.config.enable_reranking:
                    chunks = self._rerank_chunks(query, chunks)
                
                # Step 6: Take top k results
                final_chunks = chunks[:k]
                
                # Create result
                search_time = (time.time() - start_time) * 1000
                result = QueryResult(
                    chunks=final_chunks,
                    query=query,
                    total_chunks=len(final_chunks),
                    search_time_ms=search_time
                )
                
                # Update stats
                self._update_retrieval_stats(search_time)
                
                # Cache result (limit cache size)
                if len(self.query_cache) < 100:
                    self.query_cache[cache_key] = result
                
                logger.info(f"Retrieved {len(final_chunks)} chunks in {search_time:.2f}ms")
                return result
                
        except Exception as e:
            search_time = (time.time() - start_time) * 1000
            logger.error(f"Failed to retrieve context: {e}")
            
            # Return empty result
            return QueryResult(
                chunks=[],
                query=query,
                total_chunks=0,
                search_time_ms=search_time
            )
    
    def _rerank_chunks(self, query: str, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """
        Rerank chunks using additional relevance signals.
        
        Args:
            query: Original query
            chunks: List of chunks to rerank
            
        Returns:
            Reranked list of chunks
        """
        try:
            # Calculate additional relevance scores
            reranked_chunks = []
            
            for chunk in chunks:
                # Combine multiple relevance signals
                scores = []
                
                # 1. Original vector similarity score
                scores.append(chunk.score or 0.0)
                
                # 2. Exact keyword matching
                query_words = set(query.lower().split())
                chunk_words = set(chunk.content.lower().split())
                keyword_overlap = len(query_words.intersection(chunk_words)) / len(query_words)
                scores.append(keyword_overlap)
                  # 3. Content type bonus (Q&A pairs get higher priority)
                if chunk.metadata and chunk.metadata.get('type') == 'qa_pair':
                    scores.append(1.5)  # 50% bonus for Q&A pairs
                elif chunk.source and 'source.txt' in chunk.source:
                    scores.append(1.3)  # 30% bonus for source.txt content
                else:
                    scores.append(1.0)
                
                # 4. Text similarity
                text_sim = calculate_similarity(query, chunk.content)
                scores.append(text_sim)
                
                # 5. Content length penalty for very short/long chunks
                content_length = len(chunk.content)
                if 50 <= content_length <= 500:
                    length_score = 1.0
                elif content_length < 50:
                    length_score = 0.7
                else:
                    length_score = 0.9
                scores.append(length_score)
                  # Calculate weighted final score
                weights = [0.3, 0.15, 0.35, 0.15, 0.05]  # Vector sim, keywords, type, text sim, length
                final_score = sum(score * weight for score, weight in zip(scores, weights))
                
                # Update chunk score
                chunk.score = final_score
                reranked_chunks.append(chunk)
            
            # Sort by final score
            reranked_chunks.sort(key=lambda x: x.score or 0.0, reverse=True)
            
            logger.debug(f"Reranked {len(chunks)} chunks")
            return reranked_chunks
            
        except Exception as e:
            logger.warning(f"Failed to rerank chunks: {e}")
            return chunks
    
    def _update_retrieval_stats(self, search_time_ms: float) -> None:
        """Update retrieval performance statistics."""
        self.retrieval_stats["total_queries"] += 1
        
        # Update average retrieval time
        total_queries = self.retrieval_stats["total_queries"]
        current_avg = self.retrieval_stats["average_retrieval_time"]
        self.retrieval_stats["average_retrieval_time"] = (
            (current_avg * (total_queries - 1) + search_time_ms) / total_queries
        )
    
    def get_context_string(self, chunks: List[DocumentChunk], max_length: Optional[int] = None) -> str:
        """
        Convert chunks to a formatted context string.
        
        Args:
            chunks: List of document chunks
            max_length: Maximum length of context string
            
        Returns:
            Formatted context string
        """
        if not chunks:
            return ""
        
        max_length = max_length or self.config.max_context_length
        context_parts = []
        current_length = 0
        
        for chunk in chunks:
            chunk_text = chunk.content.strip()
            
            # Add source information for Q&A pairs
            if chunk.metadata and chunk.metadata.get('type') == 'qa_pair':
                chunk_text = f"[BPI Loan Information] {chunk_text}"
            
            # Check if adding this chunk would exceed max length
            if current_length + len(chunk_text) > max_length and context_parts:
                break
            
            context_parts.append(chunk_text)
            current_length += len(chunk_text)
        
        return "\n\n".join(context_parts)
    
    def clear_cache(self) -> None:
        """Clear the query cache."""
        self.query_cache.clear()
        logger.info("Query cache cleared")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get RAG service statistics.
        
        Returns:
            Dictionary with performance and usage statistics
        """
        doc_stats = self.document_service.get_document_statistics(self.document_chunks)
        
        return {
            "vector_store_initialized": self.vector_store is not None,
            "embedding_model": self.config.embedding_model,
            "retrieval_stats": self.retrieval_stats.copy(),
            "cache_size": len(self.query_cache),
            "document_stats": doc_stats,
            "config": {
                "chunk_size": self.config.chunk_size,
                "chunk_overlap": self.config.chunk_overlap,
                "top_k_retrieval": self.config.top_k_retrieval,
                "similarity_threshold": self.config.similarity_threshold,
                "max_context_length": self.config.max_context_length
            }
        }
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check on the RAG service.
        
        Returns:
            Health status information
        """
        try:
            if not self.vector_store:
                return {
                    "status": "unhealthy",
                    "error": "Vector store not initialized"
                }
            
            if not self.document_chunks:
                return {
                    "status": "unhealthy", 
                    "error": "No documents loaded"
                }
            
            # Test retrieval
            test_result = self.retrieve_context("test query", k=1)
            
            return {
                "status": "healthy",
                "total_chunks": len(self.document_chunks),
                "vector_store_ready": True,
                "test_retrieval_time_ms": test_result.search_time_ms,
                "embedding_model": self.config.embedding_model
            }
            
        except Exception as e:
            logger.error(f"RAG health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e)
            }

    def _should_rebuild_index(self) -> bool:
        """
        Check if the index should be rebuilt due to document changes.
        
        Returns:
            True if rebuild is needed
        """
        try:
            # Check if vector store exists
            if not os.path.exists(self.config.vector_store_path):
                logger.info("Vector store does not exist, rebuild needed")
                return True
            
            # Check if chunks file exists
            chunks_file = os.path.join(self.config.vector_store_path, "chunks.json")
            if not os.path.exists(chunks_file):
                logger.info("Chunks file does not exist, rebuild needed")
                return True
            
            # Check document modification times
            current_docs = self._get_document_modification_times()
            stored_docs = self._get_stored_document_info()
            
            if not stored_docs:
                logger.info("No stored document info, rebuild needed")
                return True
            
            # Check if any documents have changed
            for doc_path, mod_time in current_docs.items():
                if doc_path not in stored_docs or stored_docs[doc_path] != mod_time:
                    logger.info(f"Document {doc_path} has changed, rebuild needed")
                    return True
            
            logger.info("All documents are up to date, no rebuild needed")
            return False
            
        except Exception as e:
            logger.warning(f"Error checking if rebuild needed: {e}, will rebuild")
            return True
    
    def _get_document_modification_times(self) -> Dict[str, float]:
        """Get modification times for all documents in the documents directory."""
        doc_times = {}
        
        try:
            if not os.path.exists(self.documents_path):
                return doc_times
            
            # Check text files
            text_files = list_files_with_extension(self.documents_path, "txt")
            for text_file in text_files:
                doc_times[text_file] = os.path.getmtime(text_file)
            
            # Check docx files (if you have them)
            docx_files = list_files_with_extension(self.documents_path, "docx")
            for docx_file in docx_files:
                doc_times[docx_file] = os.path.getmtime(docx_file)
            
            logger.debug(f"Found {len(doc_times)} documents with modification times")
            
        except Exception as e:
            logger.error(f"Error getting document modification times: {e}")
        
        return doc_times
    
    def _get_stored_document_info(self) -> Dict[str, float]:
        """Get stored document modification times from the vector store."""
        try:
            chunks_file = os.path.join(self.config.vector_store_path, "chunks.json")
            if not os.path.exists(chunks_file):
                return {}
            
            with open(chunks_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            return data.get('document_times', {})
            
        except Exception as e:
            logger.error(f"Error getting stored document info: {e}")
            return {}

    def force_rebuild_index(self) -> bool:
        """
        Force rebuild the entire index by clearing existing data.
        
        Returns:
            True if successful
        """
        try:
            logger.info("Force rebuilding RAG index...")
            
            # Clear existing vector store
            if os.path.exists(self.config.vector_store_path):
                import shutil
                shutil.rmtree(self.config.vector_store_path)
                logger.info("Cleared existing vector store")
            
            # Clear document chunks
            self.document_chunks = []
            
            # Rebuild
            return self.initialize(force_rebuild=True)
            
        except Exception as e:
            logger.error(f"Failed to force rebuild index: {e}")
            return False
