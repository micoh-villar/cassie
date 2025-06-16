"""
Web routes for EASTella (HTML pages).
"""

from flask import Blueprint, render_template, current_app
import logging

logger = logging.getLogger(__name__)

# Create web blueprint
web_bp = Blueprint('web', __name__)


@web_bp.route('/')
@web_bp.route('/home')
def home():
    """
    Render the main chat interface.
    """
    try:
        config = current_app.config['EASTELLA_CONFIG']
        
        # Get basic statistics for the page
        chat_engine = current_app.config['CHAT_ENGINE']
        stats = chat_engine.get_statistics()
        
        # Extract relevant info for the template
        context = {
            'app_name': 'EASTella',
            'university_name': 'University of the East',
            'total_documents': stats.get('rag_stats', {}).get('document_stats', {}).get('total_chunks', 0),
            'sessions_enabled': config.enable_session_management,
            'version': '2.0.0'
        }
        
        return render_template('home.html', **context)
        
    except Exception as e:
        logger.error(f"Error rendering home page: {e}")
        return render_template('error.html', 
                             error_message="Unable to load the chat interface. Please try again later."), 500


@web_bp.route('/health')
def health_page():
    """
    Render a health status page.
    """
    try:
        chat_engine = current_app.config['CHAT_ENGINE']
        health_status = chat_engine.health_check()
        
        return render_template('health.html', health_status=health_status)
        
    except Exception as e:
        logger.error(f"Error rendering health page: {e}")
        return render_template('error.html',
                             error_message="Unable to load health status."), 500


@web_bp.route('/about')
def about():
    """
    Render an about page with information about EASTella.
    """
    return render_template('about.html')


@web_bp.route('/api-docs')
def api_docs():
    """
    Render API documentation page.
    """
    return render_template('api_docs.html')


# Error handlers for web routes
@web_bp.errorhandler(404)
def web_not_found(error):
    return render_template('error.html', 
                          error_code=404,
                          error_message="The page you're looking for doesn't exist."), 404


@web_bp.errorhandler(500)
def web_internal_error(error):
    logger.error(f"Internal error in web routes: {error}")
    return render_template('error.html',
                          error_code=500, 
                          error_message="An internal error occurred. Please try again later."), 500
