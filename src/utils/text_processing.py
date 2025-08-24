"""
Text processing utilities for enhanced RAG functionality.
"""

import re
import string
from typing import List, Dict, Tuple, Set
import math
from collections import Counter
import logging

logger = logging.getLogger(__name__)


def preprocess_text(text: str) -> str:
    """
    Preprocess text for better embedding and retrieval.
    
    Args:
        text: Raw text to preprocess
        
    Returns:
        Preprocessed text
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove excessive punctuation but keep sentence structure
    text = re.sub(r'[^\w\s.!?,-]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def extract_keywords(text: str, max_keywords: int = 10) -> List[str]:
    """
    Extract important keywords from text using TF-IDF-like scoring.
    
    Args:
        text: Input text
        max_keywords: Maximum number of keywords to return
        
    Returns:
        List of extracted keywords
    """
    # Preprocess text
    text = preprocess_text(text)
    
    # Remove stopwords
    stopwords = get_stopwords()
    words = [word for word in text.split() if word not in stopwords and len(word) > 2]
    
    # Count word frequencies
    word_freq = Counter(words)
    
    # Simple scoring: combine frequency with word length
    scored_words = []
    for word, freq in word_freq.items():
        # Boost longer words and loan-related terms
        length_bonus = min(len(word) / 10, 1.0)
        loan_bonus = 1.5 if is_loan_term(word) else 1.0
        score = freq * length_bonus * loan_bonus
        scored_words.append((word, score))
    
    # Sort by score and return top keywords
    scored_words.sort(key=lambda x: x[1], reverse=True)
    return [word for word, score in scored_words[:max_keywords]]


def calculate_similarity(text1: str, text2: str) -> float:
    """
    Calculate simple cosine similarity between two texts.
    
    Args:
        text1: First text
        text2: Second text
        
    Returns:
        Similarity score between 0 and 1
    """
    # Preprocess texts
    words1 = set(preprocess_text(text1).split())
    words2 = set(preprocess_text(text2).split())
    
    # Calculate Jaccard similarity as a simple alternative to cosine
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    if not union:
        return 0.0
    
    return len(intersection) / len(union)


def expand_query(query: str) -> List[str]:
    """
    Expand query with synonyms and related terms for better retrieval.
    
    Args:
        query: Original query
        
    Returns:
        List of expanded query terms
    """
    # BPI loan domain synonyms
    synonyms = {
        'loan': ['credit', 'financing', 'advance', 'mortgage'],
        'credit': ['loan', 'financing', 'advance', 'borrowing'],
        'mortgage': ['home loan', 'housing loan', 'property loan'],
        'personal loan': ['personal credit', 'unsecured loan', 'consumer loan'],
        'business loan': ['commercial loan', 'business credit', 'enterprise financing'],
        'car loan': ['auto loan', 'vehicle financing', 'car financing'],
        'interest rate': ['rate', 'apr', 'annual percentage rate', 'cost of borrowing'],
        'requirements': ['criteria', 'qualifications', 'eligibility', 'conditions'],
        'application': ['request', 'submission', 'form', 'process'],
        'approval': ['acceptance', 'authorization', 'clearance', 'consent'],
        'documents': ['papers', 'requirements', 'supporting documents', 'proof'],
        'collateral': ['security', 'guarantee', 'pledge', 'asset'],
        'down payment': ['initial payment', 'deposit', 'advance payment'],
        'monthly payment': ['installment', 'monthly installment', 'payment'],
        'term': ['duration', 'period', 'length', 'tenure'],
        'amount': ['sum', 'total', 'figure', 'value'],
        'eligibility': ['qualification', 'requirements', 'criteria', 'conditions'],
        'income': ['earnings', 'salary', 'wages', 'revenue'],
        'employment': ['job', 'work', 'occupation', 'position'],
        'credit score': ['credit rating', 'credit history', 'credit standing'],
        'debt ratio': ['debt-to-income ratio', 'debt burden', 'financial ratio']
    }
    
    expanded_terms = []
    words = preprocess_text(query).split()
    
    for word in words:
        expanded_terms.append(word)
        if word in synonyms:
            expanded_terms.extend(synonyms[word])
    
    return list(set(expanded_terms))  # Remove duplicates


def chunk_text_smart(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, any]]:
    """
    Smart text chunking that respects sentence and paragraph boundaries.
    
    Args:
        text: Text to chunk
        chunk_size: Target chunk size in characters
        overlap: Overlap between chunks in characters
        
    Returns:
        List of chunk dictionaries with metadata
    """
    if not text or len(text) <= chunk_size:
        return [{'content': text, 'start': 0, 'end': len(text), 'chunk_id': 0}]
    
    chunks = []
    chunk_id = 0
    start = 0
    
    # Split into sentences first
    sentences = re.split(r'(?<=[.!?])\s+', text)
    
    while start < len(text):
        current_chunk = ""
        current_pos = start
        sentence_idx = 0
        
        # Find sentences that fit in current chunk
        for i, sentence in enumerate(sentences):
            sentence_start = text.find(sentence, current_pos)
            if sentence_start == -1:
                continue
                
            sentence_end = sentence_start + len(sentence)
            
            # Check if adding this sentence would exceed chunk size
            if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
                break
                
            current_chunk += sentence + " "
            current_pos = sentence_end
            sentence_idx = i
        
        # If no sentences fit, just take characters up to chunk_size
        if not current_chunk:
            end = min(start + chunk_size, len(text))
            current_chunk = text[start:end]
            current_pos = end
        
        chunks.append({
            'content': current_chunk.strip(),
            'start': start,
            'end': current_pos,
            'chunk_id': chunk_id,
            'length': len(current_chunk.strip())
        })
        
        chunk_id += 1
        start = max(current_pos - overlap, start + 1)  # Prevent infinite loop
        
        if start >= len(text):
            break
    
    return chunks


def get_stopwords() -> Set[str]:
    """Get common English stopwords."""
    return {
        'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
        'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
        'to', 'was', 'will', 'with', 'the', 'this', 'but', 'they', 'have',
        'had', 'what', 'said', 'each', 'which', 'she', 'do', 'how', 'their',
        'if', 'up', 'out', 'many', 'then', 'them', 'these', 'so', 'some',
        'her', 'would', 'make', 'like', 'into', 'him', 'time', 'two', 'more',
        'go', 'no', 'way', 'could', 'my', 'than', 'first', 'been', 'call',
        'who', 'oil', 'sit', 'now', 'find', 'down', 'day', 'did', 'get',
        'may', 'part', 'over', 'new', 'sound', 'take', 'only', 'little',
        'work', 'know', 'place', 'year', 'live', 'me', 'back', 'give',
        'most', 'very', 'after', 'thing', 'our', 'just', 'name', 'good',
        'sentence', 'man', 'think', 'say', 'great', 'where', 'help',
        'through', 'much', 'before', 'line', 'right', 'too', 'mean',
        'old', 'any', 'same', 'tell', 'boy', 'follow', 'came', 'want',
        'show', 'also', 'around', 'form', 'three', 'small', 'set', 'put',
        'end', 'why', 'again', 'turn', 'here', 'off', 'went', 'own',
        'under', 'last', 'read', 'never', 'am', 'us', 'left', 'add',
        'big', 'picture', 'even', 'between', 'old', 'being', 'both',
        'together', 'about', 'father', 'still', 'should', 'home', 'give',
        'air', 'away', 'mother', 'thing', 'world', 'school', 'still',
        'try', 'kind', 'hand', 'picture', 'again', 'change', 'play',
        'spell', 'found', 'study', 'learn', 'should', 'add', 'food',
        'four', 'between', 'keep', 'last', 'never', 'start', 'city',
        'earth', 'eye', 'light', 'thought', 'head', 'story', 'saw',
        'far', 'sea', 'draw', 'left', 'late', 'run', 'dont', 'while',
        'press', 'close', 'night', 'real', 'life', 'few', 'stop'
    }


def is_loan_term(word: str) -> bool:
    """Check if a word is related to BPI loan/financial domain."""
    loan_terms = {
        'loan', 'credit', 'mortgage', 'personal', 'business', 'car', 'auto',
        'interest', 'rate', 'apr', 'requirements', 'application', 'approval',
        'documents', 'collateral', 'down payment', 'monthly', 'payment',
        'term', 'amount', 'eligibility', 'income', 'employment', 'credit score',
        'debt', 'ratio', 'financing', 'advance', 'borrowing', 'security',
        'guarantee', 'pledge', 'asset', 'installment', 'duration', 'period',
        'qualification', 'criteria', 'conditions', 'earnings', 'salary',
        'wages', 'revenue', 'job', 'work', 'occupation', 'position',
        'rating', 'history', 'standing', 'burden', 'financial', 'consumer',
        'commercial', 'enterprise', 'vehicle', 'property', 'housing', 'home'
    }
    return word.lower() in loan_terms
