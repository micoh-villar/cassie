"""
Test script for EASTella Flask implementation.
"""

import os
import sys
import json
import time
import requests
from typing import Dict, Any

# Add src to path for testing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that all modules can be imported successfully."""
    print("Testing imports...")
    
    try:
        from src.models.chat_models import ChatRequest, ChatResponse
        from src.models.config_models import AppConfig
        from src.services.rag_service import RAGService
        from src.services.llm_service import LLMService
        from src.core.chat_engine import ChatEngine
        from src.core.app_factory import create_app
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_config():
    """Test configuration loading."""
    print("Testing configuration...")
    
    try:
        from src.models.config_models import AppConfig
        
        # Test default config
        config = AppConfig()
        assert config.host == "0.0.0.0"
        assert config.port == 7860
        assert config.rag_config.chunk_size == 1000
        
        # Test environment config
        os.environ['FLASK_PORT'] = '8080'
        config = AppConfig.from_env()
        assert config.port == 8080
        
        print("✓ Configuration tests passed")
        return True
    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        return False

def test_models():
    """Test data models."""
    print("Testing data models...")
    
    try:
        from src.models.chat_models import ChatRequest, ChatResponse, DocumentChunk
        from datetime import datetime
        
        # Test ChatRequest
        request = ChatRequest(
            query="Test query",
            session_id="test-session",
            context_limit=3
        )
        assert request.query == "Test query"
        assert request.context_limit == 3
        
        # Test DocumentChunk
        chunk = DocumentChunk(
            content="Test content",
            source="test.txt",
            chunk_id="test-1"
        )
        assert chunk.content == "Test content"
        
        # Test ChatResponse
        response = ChatResponse(
            answer="Test answer",
            query="Test query",
            processing_time_ms=100.0
        )
        assert response.answer == "Test answer"
        assert isinstance(response.timestamp, datetime)
        
        print("✓ Data model tests passed")
        return True
    except Exception as e:
        print(f"✗ Data model test failed: {e}")
        return False

def test_utilities():
    """Test utility functions."""
    print("Testing utilities...")
    
    try:
        from src.utils.validation_utils import validate_query, sanitize_input
        from src.utils.text_processing import preprocess_text, extract_keywords
        
        # Test validation
        is_valid, error = validate_query("What is UE?")
        assert is_valid is True
        assert error is None
        
        is_valid, error = validate_query("")
        assert is_valid is False
        
        # Test sanitization
        clean_text = sanitize_input("<script>alert('test')</script>Hello")
        assert "<script>" not in clean_text
        assert "Hello" in clean_text
        
        # Test text processing
        processed = preprocess_text("Hello World! This is a test.")
        assert processed == "hello world! this is a test."
        
        keywords = extract_keywords("University of the East computer science program")
        assert len(keywords) > 0
        
        print("✓ Utility tests passed")
        return True
    except Exception as e:
        print(f"✗ Utility test failed: {e}")
        return False

def test_document_processing():
    """Test document processing."""
    print("Testing document processing...")
    
    try:
        from src.services.document_service import DocumentService
        from src.models.config_models import RAGConfig
        
        config = RAGConfig()
        service = DocumentService(config)
        
        # Test Q&A parsing
        qa_content = """Question: What is UE?
Answer: University of the East

Question: Where is it located?
Answer: Manila, Philippines"""
        
        qa_pairs = service._parse_qa_content(qa_content)
        assert len(qa_pairs) == 2
        assert qa_pairs[0][0] == "What is UE?"
        assert qa_pairs[0][1] == "University of the East"
        
        print("✓ Document processing tests passed")
        return True
    except Exception as e:
        print(f"✗ Document processing test failed: {e}")
        return False

def test_app_creation():
    """Test Flask app creation."""
    print("Testing Flask app creation...")
    
    try:
        from src.core.app_factory import create_app
        from src.models.config_models import AppConfig
        
        # Create test config
        config = AppConfig()
        config.debug = True
        config.documents_path = "documents"
        
        # Set dummy HF token for testing
        os.environ['HF_TOKEN'] = 'dummy-token-for-testing'
        
        # Create app
        app, chat_engine = create_app(config)
        
        assert app is not None
        assert chat_engine is not None
        assert app.config['DEBUG'] is True
        
        print("✓ Flask app creation test passed")
        return True
    except Exception as e:
        print(f"✗ Flask app creation test failed: {e}")
        return False

def run_all_tests():
    """Run all tests."""
    print("=" * 50)
    print("EASTella Flask Implementation Tests")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_config,
        test_models,
        test_utilities,
        test_document_processing,
        test_app_creation
    ]
    
    passed = 0
    total = len(tests)
    
    for test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"✗ {test_func.__name__} failed with exception: {e}")
        print()
    
    print("=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The implementation is ready.")
        return True
    else:
        print("❌ Some tests failed. Please check the implementation.")
        return False

def test_api_endpoints(base_url: str = "http://localhost:7860"):
    """Test API endpoints if server is running."""
    print(f"Testing API endpoints at {base_url}...")
    
    try:
        # Test health endpoint
        response = requests.get(f"{base_url}/api/health", timeout=10)
        if response.status_code == 200:
            print("✓ Health endpoint working")
            health_data = response.json()
            print(f"  Overall status: {health_data.get('overall_status', 'unknown')}")
        else:
            print(f"✗ Health endpoint returned {response.status_code}")
            return False
        
        # Test chat endpoint
        chat_data = {
            "query": "What is UE?",
            "context_limit": 2
        }
        
        response = requests.post(
            f"{base_url}/api/chat",
            json=chat_data,
            timeout=30
        )
        
        if response.status_code == 200:
            print("✓ Chat endpoint working")
            chat_response = response.json()
            print(f"  Response: {chat_response.get('answer', 'No answer')[:100]}...")
            print(f"  Processing time: {chat_response.get('processing_time_ms', 0):.1f}ms")
        else:
            print(f"✗ Chat endpoint returned {response.status_code}")
            print(f"  Error: {response.text}")
            return False
        
        return True
        
    except requests.exceptions.ConnectionError:
        print("✗ Could not connect to server. Make sure it's running.")
        return False
    except Exception as e:
        print(f"✗ API test failed: {e}")
        return False

if __name__ == "__main__":
    # Run unit tests
    success = run_all_tests()
    
    # Test API if requested
    if len(sys.argv) > 1 and sys.argv[1] == "--api":
        print("\n" + "=" * 50)
        print("API Endpoint Tests")
        print("=" * 50)
        base_url = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:7860"
        api_success = test_api_endpoints(base_url)
        success = success and api_success
    
    sys.exit(0 if success else 1)
