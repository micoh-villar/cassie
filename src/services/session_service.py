"""
Session management service for handling user conversations.
"""

import time
import uuid
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import logging
import threading

from ..models.chat_models import ChatSession, ConversationTurn, DocumentChunk
from ..utils.file_utils import save_json_file, load_json_file

logger = logging.getLogger(__name__)


class SessionService:
    """Service for managing user chat sessions and conversation history."""
    
    def __init__(self, session_timeout_minutes: int = 60, max_sessions: int = 1000):
        """
        Initialize the session service.
        
        Args:
            session_timeout_minutes: Session timeout in minutes
            max_sessions: Maximum number of active sessions
        """
        self.session_timeout = timedelta(minutes=session_timeout_minutes)
        self.max_sessions = max_sessions
        
        # In-memory session storage (in production, use Redis or database)
        self.sessions: Dict[str, ChatSession] = {}
        
        # Thread lock for thread-safe operations
        self._lock = threading.Lock()
        
        # Cleanup thread
        self._cleanup_thread = None
        self._start_cleanup_thread()
        
    def create_session(self, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Create a new chat session.
        
        Args:
            metadata: Optional session metadata
            
        Returns:
            Session ID
        """
        with self._lock:
            session_id = str(uuid.uuid4())
            
            session = ChatSession(
                session_id=session_id,
                turns=[],
                created_at=datetime.now(),
                last_active=datetime.now(),
                metadata=metadata or {}
            )
            
            self.sessions[session_id] = session
            
            # Clean up old sessions if we exceed max
            if len(self.sessions) > self.max_sessions:
                self._cleanup_old_sessions()
            
            logger.info(f"Created new session: {session_id}")
            return session_id
    
    def get_session(self, session_id: str) -> Optional[ChatSession]:
        """
        Get a chat session by ID.
        
        Args:
            session_id: Session ID
            
        Returns:
            ChatSession if found, None otherwise
        """
        with self._lock:
            session = self.sessions.get(session_id)
            
            if session:
                # Check if session is expired
                if self._is_session_expired(session):
                    self.delete_session(session_id)
                    return None
                
                # Update last active time
                session.last_active = datetime.now()
                
            return session
    
    def add_conversation_turn(
        self,
        session_id: str,
        query: str,
        response: str,
        retrieved_chunks: List[DocumentChunk],
        confidence_score: Optional[float] = None,
        processing_time_ms: float = 0.0
    ) -> bool:
        """
        Add a conversation turn to a session.
        
        Args:
            session_id: Session ID
            query: User query
            response: Bot response
            retrieved_chunks: Retrieved document chunks
            confidence_score: Response confidence score
            processing_time_ms: Processing time in milliseconds
            
        Returns:
            True if added successfully
        """
        session = self.get_session(session_id)
        if not session:
            logger.warning(f"Session not found: {session_id}")
            return False
        
        with self._lock:
            turn = ConversationTurn(
                query=query,
                response=response,
                timestamp=datetime.now(),
                retrieved_chunks=retrieved_chunks,
                confidence_score=confidence_score,
                processing_time_ms=processing_time_ms
            )
            
            session.add_turn(turn)
            
            # Limit conversation history length
            max_turns = 50  # Keep last 50 turns
            if len(session.turns) > max_turns:
                session.turns = session.turns[-max_turns:]
            
            logger.debug(f"Added turn to session {session_id}")
            return True
    
    def get_conversation_history(
        self,
        session_id: str,
        max_turns: int = 10
    ) -> List[ConversationTurn]:
        """
        Get conversation history for a session.
        
        Args:
            session_id: Session ID
            max_turns: Maximum number of turns to return
            
        Returns:
            List of conversation turns
        """
        session = self.get_session(session_id)
        if not session:
            return []
        
        return session.turns[-max_turns:] if len(session.turns) > max_turns else session.turns
    
    def get_conversation_context(
        self,
        session_id: str,
        max_turns: int = 5
    ) -> str:
        """
        Get formatted conversation context for a session.
        
        Args:
            session_id: Session ID
            max_turns: Maximum number of turns to include
            
        Returns:
            Formatted conversation context
        """
        session = self.get_session(session_id)
        if not session:
            return ""
        
        return session.get_recent_context(max_turns)
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a chat session.
        
        Args:
            session_id: Session ID
            
        Returns:
            True if deleted successfully
        """
        with self._lock:
            if session_id in self.sessions:
                del self.sessions[session_id]
                logger.info(f"Deleted session: {session_id}")
                return True
            return False
    
    def _is_session_expired(self, session: ChatSession) -> bool:
        """
        Check if a session is expired.
        
        Args:
            session: Chat session to check
            
        Returns:
            True if session is expired
        """
        return datetime.now() - session.last_active > self.session_timeout
    
    def _cleanup_old_sessions(self) -> None:
        """Clean up expired sessions."""
        current_time = datetime.now()
        expired_sessions = []
        
        for session_id, session in self.sessions.items():
            if current_time - session.last_active > self.session_timeout:
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            del self.sessions[session_id]
        
        if expired_sessions:
            logger.info(f"Cleaned up {len(expired_sessions)} expired sessions")
    
    def _start_cleanup_thread(self) -> None:
        """Start the background cleanup thread."""
        def cleanup_worker():
            while True:
                try:
                    time.sleep(300)  # Run cleanup every 5 minutes
                    with self._lock:
                        self._cleanup_old_sessions()
                except Exception as e:
                    logger.error(f"Error in cleanup thread: {e}")
        
        self._cleanup_thread = threading.Thread(target=cleanup_worker, daemon=True)
        self._cleanup_thread.start()
        logger.info("Started session cleanup thread")
    
    def get_session_statistics(self) -> Dict[str, Any]:
        """
        Get session statistics.
        
        Returns:
            Dictionary with session statistics
        """
        with self._lock:
            if not self.sessions:
                return {
                    "total_sessions": 0,
                    "active_sessions": 0,
                    "total_turns": 0,
                    "average_turns_per_session": 0
                }
            
            total_turns = sum(len(session.turns) for session in self.sessions.values())
            
            # Calculate session durations
            session_durations = []
            for session in self.sessions.values():
                duration = (session.last_active - session.created_at).total_seconds() / 60
                session_durations.append(duration)
            
            return {
                "total_sessions": len(self.sessions),
                "active_sessions": len(self.sessions),
                "total_turns": total_turns,
                "average_turns_per_session": total_turns / len(self.sessions),
                "average_session_duration_minutes": sum(session_durations) / len(session_durations),
                "longest_session_duration_minutes": max(session_durations) if session_durations else 0,
                "session_timeout_minutes": self.session_timeout.total_seconds() / 60
            }
    
    def export_session_data(self, output_path: str) -> bool:
        """
        Export session data for analysis.
        
        Args:
            output_path: Path to save session data
            
        Returns:
            True if exported successfully
        """
        try:
            with self._lock:
                # Convert sessions to serializable format
                sessions_data = []
                
                for session in self.sessions.values():
                    session_data = {
                        "session_id": session.session_id,
                        "created_at": session.created_at.isoformat(),
                        "last_active": session.last_active.isoformat(),
                        "metadata": session.metadata,
                        "turns": []
                    }
                    
                    for turn in session.turns:
                        turn_data = {
                            "query": turn.query,
                            "response": turn.response,
                            "timestamp": turn.timestamp.isoformat(),
                            "confidence_score": turn.confidence_score,
                            "processing_time_ms": turn.processing_time_ms,
                            "retrieved_chunks_count": len(turn.retrieved_chunks)
                        }
                        session_data["turns"].append(turn_data)
                    
                    sessions_data.append(session_data)
                
                # Save to file
                export_data = {
                    "export_timestamp": datetime.now().isoformat(),
                    "total_sessions": len(sessions_data),
                    "sessions": sessions_data
                }
                
                success = save_json_file(export_data, output_path)
                
                if success:
                    logger.info(f"Exported {len(sessions_data)} sessions to {output_path}")
                
                return success
                
        except Exception as e:
            logger.error(f"Failed to export session data: {e}")
            return False
    
    def import_session_data(self, input_path: str) -> bool:
        """
        Import session data from a file.
        
        Args:
            input_path: Path to session data file
            
        Returns:
            True if imported successfully
        """
        try:
            data = load_json_file(input_path)
            if not data:
                return False
            
            with self._lock:
                imported_count = 0
                
                for session_data in data.get("sessions", []):
                    try:
                        # Create session object
                        session = ChatSession(
                            session_id=session_data["session_id"],
                            turns=[],
                            created_at=datetime.fromisoformat(session_data["created_at"]),
                            last_active=datetime.fromisoformat(session_data["last_active"]),
                            metadata=session_data.get("metadata", {})
                        )
                        
                        # Add turns (without full chunk data for simplicity)
                        for turn_data in session_data.get("turns", []):
                            turn = ConversationTurn(
                                query=turn_data["query"],
                                response=turn_data["response"],
                                timestamp=datetime.fromisoformat(turn_data["timestamp"]),
                                retrieved_chunks=[],  # Don't restore full chunk data
                                confidence_score=turn_data.get("confidence_score"),
                                processing_time_ms=turn_data.get("processing_time_ms", 0.0)
                            )
                            session.turns.append(turn)
                        
                        self.sessions[session.session_id] = session
                        imported_count += 1
                        
                    except Exception as e:
                        logger.warning(f"Failed to import session {session_data.get('session_id')}: {e}")
                
                logger.info(f"Imported {imported_count} sessions from {input_path}")
                return imported_count > 0
                
        except Exception as e:
            logger.error(f"Failed to import session data: {e}")
            return False
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check on the session service.
        
        Returns:
            Health status information
        """
        try:
            with self._lock:
                stats = self.get_session_statistics()
                
                return {
                    "status": "healthy",
                    "active_sessions": stats["active_sessions"],
                    "total_turns": stats["total_turns"],
                    "cleanup_thread_alive": self._cleanup_thread.is_alive() if self._cleanup_thread else False,
                    "memory_usage_sessions": len(self.sessions)
                }
                
        except Exception as e:
            logger.error(f"Session service health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e)
            }
