"""
Configuration models for CASSIE application.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import os


@dataclass
class ModelConfig:
    """Configuration for the language model."""
    model_name: str = "gemini-1.5-flash"
    max_tokens: int = 500
    temperature: float = 0.1
    top_p: float = 0.9
    api_key: Optional[str] = None
    timeout_seconds: int = 30
    
    def __post_init__(self) -> None:
        """Set API key from environment if not provided."""
        if self.api_key is None:
            self.api_key = os.getenv("GEMINI_API_KEY")
            if not self.api_key:
                raise ValueError("GEMINI_API_KEY environment variable is required")


@dataclass
class RAGConfig:
    """Configuration for RAG pipeline."""
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k_retrieval: int = 3
    similarity_threshold: float = 0.0
    max_context_length: int = 4000
    enable_reranking: bool = True
    enable_query_expansion: bool = True
    vector_store_path: str = "data/vector_store"


@dataclass  
class AppConfig:
    """Main application configuration."""
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 7860
    documents_path: str = "documents"
    templates_path: str = "templates"
    static_path: str = "static"
    
    # Feature flags
    enable_session_management: bool = True
    enable_analytics: bool = True
    enable_caching: bool = True
    enable_rate_limiting: bool = True
    
    # Logging
    log_level: str = "INFO"
    log_file: Optional[str] = "logs/cassie.log"
    
    # Security
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    max_request_size: int = 1024 * 1024  # 1MB
    
    # Performance
    cache_ttl_seconds: int = 3600
    max_concurrent_requests: int = 100
    request_timeout_seconds: int = 30
    
    # RAG and Model configs
    rag_config: RAGConfig = field(default_factory=RAGConfig)
    model_config: ModelConfig = field(default_factory=ModelConfig)
    
    @classmethod
    def from_env(cls) -> 'AppConfig':
        """Create configuration from environment variables."""
        return cls(
            debug=os.getenv("FLASK_DEBUG", "False").lower() == "true",
            host=os.getenv("FLASK_HOST", "0.0.0.0"),
            port=int(os.getenv("FLASK_PORT", "7860")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )
