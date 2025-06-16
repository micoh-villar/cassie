"""
API routes for EASTella chat functionality.
"""

import time
import uuid
from flask import Blueprint, request, jsonify, current_app
import logging
from typing import Optional

from ..models.chat_models import ChatRequest, ChatResponse
from ..core.chat_engine import ChatEngine
from ..utils.validation_utils import validate_query, validate_session_id

logger = logging.getLogger(__name__)

# Create API blueprint
api_bp = Blueprint('api', __name__)


@api_bp.route('/chat', methods=['POST'])
def chat():
    """
    Main chat endpoint for processing user queries.
    
    Expected JSON payload:
    {
        "query": "User question",
        "session_id": "optional-session-id",
        "context_limit": 3,
        "include_metadata": false
    }
    """
    try:
        # Get chat engine from app context
        chat_engine: ChatEngine = current_app.config['CHAT_ENGINE']
        
        # Parse request
        data = request.get_json()
        
        if not data:
            return jsonify({
                'error': 'Invalid JSON payload',
                'status_code': 400
            }), 400
        
        # Extract and validate query
        query = data.get('query', '').strip()
        if not query:
            return jsonify({
                'error': 'Query is required',
                'status_code': 400
            }), 400
        
        # Validate query
        is_valid, error_message = validate_query(query)
        if not is_valid:
            return jsonify({
                'error': f'Invalid query: {error_message}',
                'status_code': 400
            }), 400
        
        # Extract optional parameters
        session_id = data.get('session_id')
        context_limit = data.get('context_limit', 3)
        include_metadata = data.get('include_metadata', False)
        
        # Validate session ID if provided
        if session_id and not validate_session_id(session_id):
            return jsonify({
                'error': 'Invalid session ID format',
                'status_code': 400
            }), 400
        
        # Validate context limit
        if not isinstance(context_limit, int) or context_limit < 1 or context_limit > 10:
            context_limit = 3
        
        # Create chat request
        chat_request = ChatRequest(
            query=query,
            session_id=session_id,
            context_limit=context_limit,
            include_metadata=include_metadata
        )
        
        # Process the request
        response = chat_engine.process_chat_request(chat_request)
        
        # Format response
        response_data = {
            'answer': response.answer,
            'query': response.query,
            'processing_time_ms': round(response.processing_time_ms, 2),
            'timestamp': response.timestamp.isoformat(),
            'confidence_score': response.confidence_score
        }
        
        # Add session ID if provided
        if response.session_id:
            response_data['session_id'] = response.session_id
        
        # Add metadata if requested
        if include_metadata and response.retrieved_chunks:
            response_data['retrieved_chunks'] = [
                {
                    'content': chunk.content[:200] + '...' if len(chunk.content) > 200 else chunk.content,
                    'source': chunk.source,
                    'score': round(chunk.score, 4) if chunk.score else None,
                    'chunk_id': chunk.chunk_id
                }
                for chunk in response.retrieved_chunks
            ]
            response_data['total_chunks_retrieved'] = len(response.retrieved_chunks)
        
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        return jsonify({
            'error': 'Internal server error',
            'message': 'An unexpected error occurred. Please try again later.',
            'status_code': 500
        }), 500


@api_bp.route('/session', methods=['POST'])
def create_session():
    """
    Create a new chat session.
    
    Expected JSON payload (optional):
    {
        "metadata": {
            "user_id": "optional-user-id",
            "context": "additional-context"
        }
    }
    """
    try:
        chat_engine: ChatEngine = current_app.config['CHAT_ENGINE']
        
        # Check if sessions are enabled
        if not chat_engine.session_service:
            return jsonify({
                'error': 'Sessions not enabled',
                'status_code': 400
            }), 400
        
        # Parse optional metadata
        data = request.get_json() or {}
        metadata = data.get('metadata', {})
        
        # Create session
        session_id = chat_engine.create_session()
        
        if not session_id:
            return jsonify({
                'error': 'Failed to create session',
                'status_code': 500
            }), 500
        
        return jsonify({
            'session_id': session_id,
            'created_at': time.time(),
            'message': 'Session created successfully'
        })
        
    except Exception as e:
        logger.error(f"Error creating session: {e}")
        return jsonify({
            'error': 'Internal server error',
            'status_code': 500
        }), 500


@api_bp.route('/session/<session_id>/history', methods=['GET'])
def get_session_history(session_id: str):
    """
    Get conversation history for a session.
    
    Query parameters:
    - max_turns: Maximum number of conversation turns to return (default: 10)
    """
    try:
        chat_engine: ChatEngine = current_app.config['CHAT_ENGINE']
        
        # Check if sessions are enabled
        if not chat_engine.session_service:
            return jsonify({
                'error': 'Sessions not enabled',
                'status_code': 400
            }), 400
        
        # Validate session ID
        if not validate_session_id(session_id):
            return jsonify({
                'error': 'Invalid session ID format',
                'status_code': 400
            }), 400
        
        # Get max_turns parameter
        max_turns = request.args.get('max_turns', 10, type=int)
        max_turns = max(1, min(max_turns, 50))  # Limit between 1 and 50
        
        # Get conversation history
        history = chat_engine.session_service.get_conversation_history(session_id, max_turns)
        
        if history is None:
            return jsonify({
                'error': 'Session not found',
                'status_code': 404
            }), 404
        
        # Format history
        history_data = []
        for turn in history:
            turn_data = {
                'query': turn.query,
                'response': turn.response,
                'timestamp': turn.timestamp.isoformat(),
                'confidence_score': turn.confidence_score,
                'processing_time_ms': turn.processing_time_ms
            }
            history_data.append(turn_data)
        
        return jsonify({
            'session_id': session_id,
            'history': history_data,
            'total_turns': len(history_data)
        })
        
    except Exception as e:
        logger.error(f"Error getting session history: {e}")
        return jsonify({
            'error': 'Internal server error',
            'status_code': 500
        }), 500


@api_bp.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint that returns the status of all services.
    """
    try:
        chat_engine: ChatEngine = current_app.config['CHAT_ENGINE']
        health_status = chat_engine.health_check()
        
        # Determine HTTP status code based on health
        if health_status['overall_status'] == 'healthy':
            status_code = 200
        elif health_status['overall_status'] == 'degraded':
            status_code = 200  # Still return 200 for degraded but functional
        else:
            status_code = 503  # Service unavailable
        
        return jsonify(health_status), status_code
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            'overall_status': 'unhealthy',
            'error': str(e),
            'status_code': 503
        }), 503


@api_bp.route('/stats', methods=['GET'])
def get_statistics():
    """
    Get comprehensive statistics about the chat engine performance.
    """
    try:
        chat_engine: ChatEngine = current_app.config['CHAT_ENGINE']
        stats = chat_engine.get_statistics()
        
        return jsonify(stats)
        
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        return jsonify({
            'error': 'Internal server error',
            'status_code': 500
        }), 500


@api_bp.route('/cache', methods=['DELETE'])
def clear_cache():
    """
    Clear all caches (requires admin access in production).
    """
    try:
        chat_engine: ChatEngine = current_app.config['CHAT_ENGINE']
        chat_engine.clear_caches()
        
        return jsonify({
            'message': 'Caches cleared successfully',
            'timestamp': time.time()
        })
        
    except Exception as e:
        logger.error(f"Error clearing cache: {e}")
        return jsonify({
            'error': 'Internal server error',
            'status_code': 500
        }), 500


@api_bp.route('/index/rebuild', methods=['POST'])
def rebuild_index():
    """
    Rebuild the RAG index (requires admin access in production).
    """
    try:
        chat_engine: ChatEngine = current_app.config['CHAT_ENGINE']
        
        logger.info("Starting index rebuild...")
        success = chat_engine.rebuild_index()
        
        if success:
            return jsonify({
                'message': 'Index rebuilt successfully',
                'timestamp': time.time()
            })
        else:
            return jsonify({
                'error': 'Failed to rebuild index',
                'status_code': 500
            }), 500
        
    except Exception as e:
        logger.error(f"Error rebuilding index: {e}")
        return jsonify({
            'error': 'Internal server error',
            'status_code': 500
        }), 500


@api_bp.route('/ask', methods=['POST'])
def ask():
    """
    Legacy ask endpoint for backward compatibility with original frontend.
    
    Expected JSON payload:
    {
        "query": "User question"
    }
    """
    try:
        # Get chat engine from app context
        chat_engine: ChatEngine = current_app.config['CHAT_ENGINE']
        
        # Parse request
        data = request.get_json()
        
        if not data:
            return jsonify({
                'answer': 'Sorry, I couldn\'t understand that.'
            }), 400
        
        # Extract query
        query = data.get('query', '').strip()
        if not query:
            return jsonify({
                'answer': 'Sorry, I couldn\'t understand that.'
            })
        
        # Validate query
        is_valid, error_msg = validate_query(query)
        if not is_valid:
            return jsonify({
                'answer': 'Sorry, I couldn\'t understand that.'
            })
        
        # Create chat request
        chat_request = ChatRequest(
            query=query,
            session_id=None,  # No session management for legacy endpoint
            context_limit=3,
            include_metadata=False
        )
          # Process query
        response = chat_engine.process_chat_request(chat_request)
        
        # Return in legacy format
        return jsonify({
            'answer': response.answer
        })
        
    except Exception as e:
        logger.error(f"Error in legacy ask endpoint: {e}")
        return jsonify({
            'answer': 'Sorry, I\'m having trouble processing your request right now. Please try again later.'
        })


# Error handlers for the API blueprint
@api_bp.errorhandler(400)
def api_bad_request(error):
    return jsonify({
        'error': 'Bad Request',
        'message': 'The request was invalid or malformed.',
        'status_code': 400
    }), 400


@api_bp.errorhandler(404)
def api_not_found(error):
    return jsonify({
        'error': 'Not Found',
        'message': 'The requested API endpoint was not found.',
        'status_code': 404
    }), 404


@api_bp.errorhandler(405)
def api_method_not_allowed(error):
    return jsonify({
        'error': 'Method Not Allowed',
        'message': 'The request method is not allowed for this endpoint.',
        'status_code': 405
    }), 405
