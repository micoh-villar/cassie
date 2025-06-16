"""
Main application entry point for EASTella.
"""

import os
import sys
import logging

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.core.app_factory import create_app, initialize_app_data
from src.models.config_models import AppConfig


def main():
    """Main entry point for the EASTella application."""
    logger = logging.getLogger(__name__)

    try:
        # Load configuration
        config = AppConfig.from_env()
        
        # Create Flask app and chat engine
        app, chat_engine = create_app(config)
        
        # Initialize the chat engine
        logger.info("Initializing EASTella chat engine...")
        
        # Force rebuild if specified in environment
        force_rebuild = os.getenv('REBUILD_INDEX', 'false').lower() == 'true'
        
        with app.app_context():
            if not initialize_app_data(app, force_rebuild):
                logger.error("Failed to initialize application data")
                sys.exit(1)
        
        logger.info(f"EASTella server starting on {config.host}:{config.port}")
        logger.info(f"Debug mode: {config.debug}")
        
        # Run the Flask application
        app.run(
            host=config.host,
            port=config.port,
            debug=config.debug,
            threaded=True
        )
        
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Failed to start EASTella server: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
