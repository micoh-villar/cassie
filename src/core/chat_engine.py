"""
Main chat engine that orchestrates RAG and LLM services.
"""

import time
from typing import Optional, Tuple, List
import logging

from ..models.chat_models import ChatRequest, ChatResponse, ConversationTurn, DocumentChunk
from ..models.config_models import AppConfig
from ..services.rag_service import RAGService
from ..services.llm_service import LLMService
from ..services.session_service import SessionService
from ..utils.validation_utils import validate_query, sanitize_input
from ..utils.logging_utils import PerformanceLogger

logger = logging.getLogger(__name__)


class ChatEngine:
    """Main chat engine that orchestrates all services."""
    
    def __init__(self, config: AppConfig):
        """
        Initialize the chat engine.
        
        Args:
            config: Application configuration
        """
        self.config = config
        
        # Initialize services
        self.rag_service = RAGService(
            config.rag_config,
            config.documents_path
        )
        self.llm_service = LLMService(config.model_config)
        
        # Session service (optional)
        self.session_service = None
        if config.enable_session_management:
            self.session_service = SessionService()
        
        # Performance tracking
        self.chat_stats = {
            "total_queries": 0,
            "successful_responses": 0,
            "failed_responses": 0,
            "average_response_time": 0.0
        }
    
    def initialize(self, force_rebuild_index: bool = False) -> bool:
        """
        Initialize the chat engine and all services.
        
        Args:
            force_rebuild_index: Whether to force rebuilding the RAG index
            
        Returns:
            True if initialization successful
        """
        try:
            logger.info("Initializing CASSIE chat engine...")
            
            # Initialize RAG service
            if not self.rag_service.initialize(force_rebuild_index):
                logger.error("Failed to initialize RAG service")
                return False
            
            logger.info("CASSIE chat engine initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize CASSIE chat engine: {e}")
            return False
    
    def process_chat_request(self, request: ChatRequest) -> ChatResponse:
        """
        Process a chat request and generate a response.
        
        Args:
            request: Chat request containing query and options
            
        Returns:
            Chat response with answer and metadata
        """
        start_time = time.time()
        
        try:
            with PerformanceLogger(logger, f"Chat request processing: {request.query[:50]}..."):
                # Step 1: Validate and sanitize input
                is_valid, error_message = validate_query(request.query)
                if not is_valid:
                    return self._create_error_response(
                        request, f"Invalid query: {error_message}", start_time
                    )
                
                sanitized_query = sanitize_input(request.query)
                
                # Step 2: Get session context (if sessions enabled)
                conversation_history = []
                if self.session_service and request.session_id:
                    conversation_history = self.session_service.get_conversation_history(
                        request.session_id, max_turns=5  # Increased from 3 to 5 for better context
                    )
                
                # Step 3: Retrieve relevant context using RAG
                query_result = self.rag_service.retrieve_context(
                    sanitized_query,
                    k=request.context_limit
                )
                
                if not query_result.chunks:
                    logger.warning(f"No relevant context found for query: {sanitized_query}")
                    return self._create_no_context_response(request, start_time)
                
                # Step 4: Format context for LLM
                context_string = self.rag_service.get_context_string(query_result.chunks)
                
                # Step 5: Generate response using LLM
                response_text, llm_time, confidence_score = self.llm_service.generate_response(
                    sanitized_query,
                    context_string,
                    conversation_history
                )
                
                # Step 6: Create response object
                processing_time = (time.time() - start_time) * 1000
                
                response = ChatResponse(
                    answer=response_text,
                    query=sanitized_query,
                    session_id=request.session_id,
                    retrieved_chunks=query_result.chunks if request.include_metadata else None,
                    processing_time_ms=processing_time,
                    confidence_score=confidence_score
                )
                
                # Step 7: Store conversation turn (if sessions enabled)
                if self.session_service and request.session_id:
                    self.session_service.add_conversation_turn(
                        request.session_id,
                        sanitized_query,
                        response_text,
                        query_result.chunks,
                        confidence_score,
                        processing_time
                    )
                
                # Step 8: Update statistics
                self._update_chat_stats(processing_time, success=True)
                
                logger.info(f"Successfully processed chat request in {processing_time:.2f}ms")
                return response
                
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            logger.error(f"Failed to process chat request: {e}")
            
            self._update_chat_stats(processing_time, success=False)
            
            return self._create_error_response(
                request,
                "I'm sorry, but I'm experiencing technical difficulties. Please try again later.",
                start_time
            )
    
    def _create_error_response(
        self,
        request: ChatRequest,
        error_message: str,
        start_time: float
    ) -> ChatResponse:
        """Create an error response."""
        processing_time = (time.time() - start_time) * 1000
        
        return ChatResponse(
            answer=error_message,
            query=request.query,
            session_id=request.session_id,
            processing_time_ms=processing_time,
            confidence_score=0.0
        )
    
    def _create_no_context_response(
        self,
        request: ChatRequest,
        start_time: float
    ) -> ChatResponse:
        """Create a response when no relevant context is found."""
        processing_time = (time.time() - start_time) * 1000
        
        return ChatResponse(
            answer="I'm sorry, but I cannot answer your query. I can only provide information related to BPI loan services based on my knowledge base.",
            query=request.query,
            session_id=request.session_id,
            processing_time_ms=processing_time,
            confidence_score=0.2
        )
    
    def _update_chat_stats(self, processing_time_ms: float, success: bool) -> None:
        """Update chat processing statistics."""
        self.chat_stats["total_queries"] += 1
        
        if success:
            self.chat_stats["successful_responses"] += 1
        else:
            self.chat_stats["failed_responses"] += 1
        
        # Update average response time
        total_queries = self.chat_stats["total_queries"]
        current_avg = self.chat_stats["average_response_time"]
        self.chat_stats["average_response_time"] = (
            (current_avg * (total_queries - 1) + processing_time_ms) / total_queries
        )
    
    def create_session(self) -> Optional[str]:
        """
        Create a new chat session.
        
        Returns:
            Session ID if sessions are enabled, None otherwise
        """
        if not self.session_service:
            return None
        
        return self.session_service.create_session()
    
    def get_session_context(self, session_id: str, max_turns: int = 5) -> str:
        """
        Get conversation context for a session.
        
        Args:
            session_id: Session ID
            max_turns: Maximum number of turns to include
            
        Returns:
            Formatted conversation context
        """
        if not self.session_service:
            return ""
        
        return self.session_service.get_conversation_context(session_id, max_turns)
    
    def clear_caches(self) -> None:
        """Clear all caches."""
        self.rag_service.clear_cache()
        logger.info("Cleared all caches")
    
    def rebuild_index(self) -> bool:
        """
        Rebuild the RAG index.
        
        Returns:
            True if successful
        """
        try:
            return self.rag_service.force_rebuild_index()
        except Exception as e:
            logger.error(f"Failed to rebuild index: {e}")
            return False
    
    def get_statistics(self) -> dict:
        """
        Get comprehensive statistics about the chat engine.
        
        Returns:
            Dictionary with statistics
        """
        stats = {
            "chat_stats": self.chat_stats.copy(),
            "rag_stats": self.rag_service.get_statistics(),
            "config": {
                "sessions_enabled": self.session_service is not None,
                "documents_path": self.config.documents_path,
                "model_name": self.config.model_config.model_name,
                "embedding_model": self.config.rag_config.embedding_model
            }
        }
        
        if self.session_service:
            stats["session_stats"] = self.session_service.get_session_statistics()
        
        return stats
    
    def health_check(self) -> dict:
        """
        Perform a comprehensive health check.
        
        Returns:
            Health status for all components
        """
        health_status = {
            "overall_status": "healthy",
            "components": {}
        }
        
        try:
            # Check RAG service
            rag_health = self.rag_service.health_check()
            health_status["components"]["rag"] = rag_health
            
            # Check LLM service
            llm_health = self.llm_service.health_check()
            health_status["components"]["llm"] = llm_health
            
            # Check session service
            if self.session_service:
                session_health = self.session_service.health_check()
                health_status["components"]["sessions"] = session_health
            
            # Determine overall status
            component_statuses = [
                comp["status"] for comp in health_status["components"].values()
            ]
            
            if any(status == "unhealthy" for status in component_statuses):
                health_status["overall_status"] = "unhealthy"
            elif any(status == "degraded" for status in component_statuses):
                health_status["overall_status"] = "degraded"
            
            # Add engine-specific metrics
            health_status["engine_stats"] = {
                "total_queries": self.chat_stats["total_queries"],
                "success_rate": (
                    self.chat_stats["successful_responses"] / max(self.chat_stats["total_queries"], 1)
                ),
                "average_response_time_ms": self.chat_stats["average_response_time"]
            }
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            health_status["overall_status"] = "unhealthy"
            health_status["error"] = str(e)
        
        return health_status
