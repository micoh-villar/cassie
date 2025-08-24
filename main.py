"""
Main application entry point for CASSIE.
"""

import os
import sys
import logging

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("Warning: python-dotenv not installed. Install with: pip install python-dotenv")
    print("Make sure to set GEMINI_API_KEY environment variable manually.")

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.core.app_factory import create_app, initialize_app_data
from src.models.config_models import AppConfig


def main():
    """Main entry point for the CASSIE application."""
    logger = logging.getLogger(__name__)

    try:
        # Load configuration
        config = AppConfig.from_env()
        
        # Validate critical paths before proceeding
        if not os.path.exists(config.documents_path):
            logger.warning(f"Documents directory does not exist: {config.documents_path}")
            # Try to create it
            try:
                os.makedirs(config.documents_path, exist_ok=True)
                logger.info(f"Created documents directory: {config.documents_path}")
            except Exception as e:
                logger.error(f"Failed to create documents directory: {e}")
                sys.exit(1)
        
        # Check if documents directory is readable
        if not os.access(config.documents_path, os.R_OK):
            logger.error(f"Documents directory is not readable: {config.documents_path}")
            sys.exit(1)
        
        # Create Flask app and chat engine
        app, chat_engine = create_app(config)
        
        # Initialize the chat engine
        logger.info("Initializing CASSIE chat engine...")
        
        # Force rebuild if specified in environment
        force_rebuild = os.getenv('REBUILD_INDEX', 'false').lower() == 'true'
        
        with app.app_context():
            if not initialize_app_data(app, force_rebuild):
                logger.error("Failed to initialize application data")
                sys.exit(1)
        
        logger.info(f"CASSIE server starting on {config.host}:{config.port}")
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
        logger.error(f"Failed to start CASSIE server: {e}")
        # Log more details about the error
        import traceback
        logger.error(f"Full error traceback: {traceback.format_exc()}")
        sys.exit(1)


if __name__ == '__main__':
    main()
