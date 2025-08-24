"""
Input validation and sanitization utilities.
"""

import re
import html
from typing import Optional, List, Tuple
import logging

logger = logging.getLogger(__name__)


def sanitize_input(text: str) -> str:
    """
    Sanitize user input to prevent injection attacks.
    
    Args:
        text: Raw input text
        
    Returns:
        Sanitized text
    """
    if not isinstance(text, str):
        return ""
    
    # HTML escape
    text = html.escape(text)
    
    # Remove potential script tags and suspicious patterns
    text = re.sub(r'<script.*?</script>', '', text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r'javascript:', '', text, flags=re.IGNORECASE)
    text = re.sub(r'on\w+\s*=', '', text, flags=re.IGNORECASE)
    
    # Normalize whitespace
    text = ' '.join(text.split())
    
    return text.strip()


def validate_query(query: str, min_length: int = 1, max_length: int = 1000) -> Tuple[bool, Optional[str]]:
    """
    Validate user query for basic requirements.
    
    Args:
        query: User query to validate
        min_length: Minimum required length
        max_length: Maximum allowed length
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(query, str):
        return False, "Query must be a string"
    
    # Sanitize first
    query = sanitize_input(query)
    
    if len(query) < min_length:
        return False, f"Query must be at least {min_length} characters long"
    
    if len(query) > max_length:
        return False, f"Query must be no more than {max_length} characters long"
    
    # Check for empty or whitespace-only
    if not query.strip():
        return False, "Query cannot be empty or contain only whitespace"
    
    # Check for suspicious patterns
    suspicious_patterns = [
        r'<script',
        r'javascript:',
        r'eval\(',
        r'function\s*\(',
        r'document\.',
        r'window\.',
    ]
    
    for pattern in suspicious_patterns:
        if re.search(pattern, query, re.IGNORECASE):
            logger.warning(f"Suspicious pattern detected in query: {pattern}")
            return False, "Query contains invalid content"
    
    return True, None


def validate_session_id(session_id: str) -> bool:
    """
    Validate session ID format.
    
    Args:
        session_id: Session ID to validate
        
    Returns:
        True if valid, False otherwise
    """
    if not isinstance(session_id, str):
        return False
    
    # Allow alphanumeric, hyphens, and underscores, 8-64 characters
    pattern = r'^[a-zA-Z0-9_-]{8,64}$'
    return bool(re.match(pattern, session_id))


def extract_question_keywords(text: str) -> List[str]:
    """
    Extract key question words and important terms from text.
    
    Args:
        text: Input text to analyze
        
    Returns:
        List of extracted keywords
    """
    # Question words
    question_words = {
        'what', 'where', 'when', 'who', 'why', 'how', 'which', 'whose',
        'can', 'could', 'would', 'should', 'is', 'are', 'was', 'were',
        'do', 'does', 'did', 'will', 'shall', 'may', 'might'
    }
    
    # BPI loan-specific keywords
    loan_keywords = {
        'loan', 'credit', 'mortgage', 'personal loan', 'business loan', 'car loan',
        'interest rate', 'requirements', 'application', 'approval', 'documents',
        'collateral', 'down payment', 'monthly payment', 'term', 'amount',
        'eligibility', 'income', 'employment', 'credit score', 'debt ratio'
    }
    
    # Clean and tokenize
    text = re.sub(r'[^\w\s]', ' ', text.lower())
    words = text.split()
    
    keywords = []
    
    # Add question words
    keywords.extend([word for word in words if word in question_words])
    
    # Add loan keywords
    keywords.extend([word for word in words if word in loan_keywords])
    
    # Add other significant words (length > 3, not common stopwords)
    stopwords = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'boy', 'did', 'man', 'car', 'she', 'use', 'her', 'now', 'oil', 'sit', 'way'}
    
    for word in words:
        if len(word) > 3 and word not in stopwords and word not in keywords:
            keywords.append(word)
    
    return list(set(keywords))  # Remove duplicates
