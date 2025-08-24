"""
Flask application factory for CASSIE.
"""

import os
from flask import Flask
from flask_cors import CORS
import logging

from ..models.config_models import AppConfig
from ..utils.logging_utils import setup_logging
from ..utils.file_utils import ensure_directory_exists
from .chat_engine import ChatEngine


def create_app(config: AppConfig = None) -> tuple[Flask, ChatEngine]:
    """
    Create and configure the Flask application.
    
    Args:
        config: Application configuration (if None, loads from environment)
        
    Returns:
        Tuple of (Flask app, ChatEngine instance)
    """
    # Load config if not provided
    if config is None:
        config = AppConfig.from_env()
      # Setup logging
    setup_logging(config.log_level, config.log_file)
    logger = logging.getLogger(__name__)
    
    # Get the project root directory (2 levels up from this file)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    
    # Create Flask app with absolute paths
    app = Flask(
        __name__,
        template_folder=os.path.join(project_root, config.templates_path),
        static_folder=os.path.join(project_root, config.static_path)
    )
    
    # Configure Flask app
    app.config.update({
        'DEBUG': config.debug,
        'MAX_CONTENT_LENGTH': config.max_request_size,
        'SECRET_KEY': os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
    })
    
    # Enable CORS
    CORS(app, origins=config.cors_origins)
    
    # Ensure required directories exist
    ensure_directory_exists(config.documents_path)
    if config.log_file:
        ensure_directory_exists(os.path.dirname(config.log_file))
    
    # Initialize chat engine
    chat_engine = ChatEngine(config)
    
    # Store config and engine in app context
    app.config['CASSIE_CONFIG'] = config
    app.config['CHAT_ENGINE'] = chat_engine
    
    # Register blueprints
    from ..api.routes import api_bp
    app.register_blueprint(api_bp, url_prefix='/api')
    
    from ..api.web_routes import web_bp
    app.register_blueprint(web_bp)
    
    # Add error handlers
    _register_error_handlers(app)
    
    # Add before/after request handlers
    _register_request_handlers(app)
    
    logger.info("Flask application created successfully")
    return app, chat_engine


def _register_error_handlers(app: Flask) -> None:
    """Register error handlers for the Flask app."""
    
    @app.errorhandler(400)
    def bad_request(error):
        return {
            'error': 'Bad Request',
            'message': 'The request was invalid or malformed.',
            'status_code': 400
        }, 400
    
    @app.errorhandler(404)
    def not_found(error):
        return {
            'error': 'Not Found',
            'message': 'The requested resource was not found.',
            'status_code': 404
        }, 404
    
    @app.errorhandler(405)
    def method_not_allowed(error):
        return {
            'error': 'Method Not Allowed',
            'message': 'The request method is not allowed for this endpoint.',
            'status_code': 405
        }, 405
    
    @app.errorhandler(413)
    def request_entity_too_large(error):
        return {
            'error': 'Request Too Large',
            'message': 'The request payload is too large.',
            'status_code': 413
        }, 413
    
    @app.errorhandler(429)
    def too_many_requests(error):
        return {
            'error': 'Too Many Requests',
            'message': 'Rate limit exceeded. Please try again later.',
            'status_code': 429
        }, 429
    
    @app.errorhandler(500)
    def internal_server_error(error):
        logger = logging.getLogger(__name__)
        logger.error(f"Internal server error: {error}")
        return {
            'error': 'Internal Server Error',
            'message': 'An unexpected error occurred. Please try again later.',
            'status_code': 500
        }, 500


def _register_request_handlers(app: Flask) -> None:
    """Register before/after request handlers."""
    
    @app.before_request
    def before_request():
        """Execute before each request."""
        # Initialize services on first request if not already done
        if not hasattr(app, '_cassie_initialized'):
            logger = logging.getLogger(__name__)
            chat_engine = app.config['CHAT_ENGINE']
            
            try:
                if not chat_engine.initialize():
                    logger.error("Failed to initialize CASSIE chat engine")
                else:
                    logger.info("CASSIE chat engine initialized successfully")
                    app._cassie_initialized = True
            except Exception as e:
                logger.error(f"Error initializing CASSIE chat engine: {e}")
        
        # Add any other pre-request logic here
        pass
    
    @app.after_request
    def after_request(response):
        """Execute after each request."""
        # Add security headers
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['X-XSS-Protection'] = '1; mode=block'
        
        return response


def initialize_app_data(app: Flask, force_rebuild: bool = False) -> bool:
    """
    Initialize application data (vector store, etc.).
    
    Args:
        app: Flask application instance
        force_rebuild: Whether to force rebuilding the data
        
    Returns:
        True if initialization successful
    """
    try:
        chat_engine = app.config['CHAT_ENGINE']
        return chat_engine.initialize(force_rebuild_index=force_rebuild)
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.error(f"Failed to initialize app data: {e}")
        return False
