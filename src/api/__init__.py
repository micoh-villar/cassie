"""
API package for EASTella Flask application.
"""

from .routes import api_bp
from .web_routes import web_bp

__all__ = [
    'api_bp',
    'web_bp'
]
