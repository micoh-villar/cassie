"""
Chat-related data models for EASTella.
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from datetime import datetime


@dataclass
class DocumentChunk:
    """Represents a chunk of document content."""
    content: str
    source: str
    page_number: Optional[int] = None
    chunk_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    score: Optional[float] = None


@dataclass
class QueryResult:
    """Result of a vector similarity search."""
    chunks: List[DocumentChunk]
    query: str
    total_chunks: int
    search_time_ms: float


@dataclass
class ChatRequest:
    """Request model for chat endpoint."""
    query: str
    session_id: Optional[str] = None
    context_limit: int = 3
    include_metadata: bool = False


@dataclass
class ChatResponse:
    """Response model for chat endpoint."""
    answer: str
    query: str
    session_id: Optional[str] = None
    retrieved_chunks: Optional[List[DocumentChunk]] = None
    processing_time_ms: float = 0.0
    timestamp: datetime = None
    confidence_score: Optional[float] = None
    
    def __post_init__(self) -> None:
        """Set timestamp if not provided."""
        if self.timestamp is None:
            self.timestamp = datetime.now()


@dataclass
class ConversationTurn:
    """Represents a single turn in a conversation."""
    query: str
    response: str
    timestamp: datetime
    retrieved_chunks: List[DocumentChunk]
    confidence_score: Optional[float] = None
    processing_time_ms: float = 0.0


@dataclass
class ChatSession:
    """Represents a chat session with conversation history."""
    session_id: str
    turns: List[ConversationTurn]
    created_at: datetime
    last_active: datetime
    metadata: Optional[Dict[str, Any]] = None
    
    def add_turn(self, turn: ConversationTurn) -> None:
        """Add a new conversation turn."""
        self.turns.append(turn)
        self.last_active = datetime.now()
    
    def get_recent_context(self, max_turns: int = 5) -> str:
        """Get recent conversation context as formatted string."""
        recent_turns = self.turns[-max_turns:] if len(self.turns) > max_turns else self.turns
        context_parts = []
        
        for turn in recent_turns:
            context_parts.append(f"User: {turn.query}")
            context_parts.append(f"Assistant: {turn.response}")
        
        return "\n".join(context_parts)
