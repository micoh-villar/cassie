---
title: EASTella Chatbot
emoji: 🎓
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "4.44.0"
app_file: main.py
pinned: false
---

# EASTella - Enhanced Flask Implementation

## Overview

This is an enhanced Flask implementation of EASTella, the University of the East chatbot, featuring:

- **Modern Python Architecture**: Well-structured, type-hinted codebase with separation of concerns
- **Enhanced RAG Pipeline**: Smart chunking, query expansion, reranking, and multi-strategy retrieval
- **Advanced Session Management**: Conversation history, context tracking, and session persistence
- **Comprehensive Error Handling**: Robust error handling with logging and monitoring
- **Production Ready**: Health checks, statistics, caching, and performance monitoring
- **Clean API Design**: RESTful API with comprehensive documentation

## Features

### 🧠 Enhanced RAG (Retrieval-Augmented Generation)
- **Smart Text Chunking**: Respects sentence and paragraph boundaries
- **Query Expansion**: Automatically expands queries with synonyms and related terms
- **Multi-Strategy Retrieval**: Combines vector similarity with keyword matching
- **Reranking**: Advanced scoring using multiple relevance signals
- **Context Optimization**: Intelligent context selection and formatting

### 💬 Advanced Chat Engine
- **Session Management**: Maintains conversation context across interactions
- **Confidence Scoring**: Provides confidence scores for responses
- **Response Validation**: Ensures responses stay within university scope
- **Performance Tracking**: Monitors response times and success rates

### 🔧 Production Features
- **Health Monitoring**: Comprehensive health checks for all components
- **Statistics & Analytics**: Detailed performance and usage statistics
- **Caching**: Query result caching for improved performance
- **Error Handling**: Graceful error handling with detailed logging
- **Type Safety**: Full type hints throughout the codebase

## Project Structure

```
eastella-flask-improved/
├── src/                          # Source code
│   ├── api/                      # API routes and web routes
│   │   ├── routes.py            # REST API endpoints
│   │   └── web_routes.py        # Web page routes
│   ├── core/                     # Core application logic
│   │   ├── app_factory.py       # Flask app factory
│   │   └── chat_engine.py       # Main chat orchestration
│   ├── models/                   # Data models and schemas
│   │   ├── chat_models.py       # Chat-related models
│   │   └── config_models.py     # Configuration models
│   ├── services/                 # Business logic services
│   │   ├── rag_service.py       # Enhanced RAG implementation
│   │   ├── llm_service.py       # Language model interface
│   │   ├── document_service.py  # Document processing
│   │   └── session_service.py   # Session management
│   └── utils/                    # Utility functions
│       ├── logging_utils.py     # Logging utilities
│       ├── validation_utils.py  # Input validation
│       ├── file_utils.py        # File operations
│       └── text_processing.py   # Text processing utilities
├── templates/                    # HTML templates
│   ├── base.html               # Base template
│   ├── home.html               # Main chat interface
│   ├── health.html             # Health status page
│   └── error.html              # Error page template
├── documents/                    # Document storage
│   └── source.txt              # Q&A pairs
├── data/                        # Generated data storage
├── tests/                       # Test files
├── logs/                        # Log files
├── main.py                      # Application entry point
├── requirements.txt             # Python dependencies
└── .env.example                # Environment variables template
```

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- Hugging Face account and API token

### Installation Steps

1. **Clone/Navigate to the project directory:**
   ```bash
   cd eastella-flask-improved
   ```

2. **Create and activate virtual environment:**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   ```bash
   # Copy the example file
   copy .env.example .env
   
   # Edit .env and add your Hugging Face token
   # HF_TOKEN=your_actual_token_here
   ```

5. **Run the application:**
   ```bash
   python main.py
   ```

The application will be available at `http://localhost:7860`

## Configuration

### Environment Variables

Key environment variables (see `.env.example` for complete list):

- `HF_TOKEN`: Your Hugging Face API token (required)
- `FLASK_HOST`: Host to bind to (default: 0.0.0.0)
- `FLASK_PORT`: Port to run on (default: 7860)
- `FLASK_DEBUG`: Enable debug mode (default: false)
- `LOG_LEVEL`: Logging level (default: INFO)
- `REBUILD_INDEX`: Force rebuild vector index on startup (default: false)

### Application Configuration

The application uses a hierarchical configuration system:
1. Default values in `config_models.py`
2. Environment variables override defaults
3. Runtime configuration can be passed to the app factory

## API Endpoints

### Chat API
- `POST /api/chat` - Process chat queries
- `POST /api/session` - Create new session
- `GET /api/session/{id}/history` - Get conversation history

### Management API
- `GET /api/health` - Health status
- `GET /api/stats` - Performance statistics
- `DELETE /api/cache` - Clear caches
- `POST /api/index/rebuild` - Rebuild search index

### Web Interface
- `GET /` - Main chat interface
- `GET /health` - Health status page
- `GET /about` - About page
- `GET /api-docs` - API documentation

## Usage Examples

### Basic Chat Query
```bash
curl -X POST http://localhost:7860/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Who is the dean of Computer Studies?",
    "context_limit": 3,
    "include_metadata": false
  }'
```

### Create Session and Chat
```bash
# Create session
SESSION_ID=$(curl -X POST http://localhost:7860/api/session | jq -r '.session_id')

# Chat with session
curl -X POST http://localhost:7860/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What programs does UE offer?",
    "session_id": "'$SESSION_ID'",
    "context_limit": 3
  }'
```

### Check Health Status
```bash
curl http://localhost:7860/api/health
```

## Development

### Type Checking
```bash
mypy src/
```

### Code Formatting
```bash
black src/
```

### Linting
```bash
flake8 src/
```

### Running Tests
```bash
pytest tests/
```

## Deployment

### Production Considerations

1. **Environment Variables:**
   - Set `FLASK_ENV=production`
   - Set `FLASK_DEBUG=false`
   - Configure proper `SECRET_KEY`
   - Set up proper logging

2. **Web Server:**
   ```bash
   # Using Gunicorn
   gunicorn -w 4 -b 0.0.0.0:7860 main:app
   ```

3. **Reverse Proxy:**
   - Use Nginx or Apache as reverse proxy
   - Configure SSL/TLS
   - Set up rate limiting

4. **Monitoring:**
   - Monitor `/api/health` endpoint
   - Set up log aggregation
   - Monitor resource usage

### Docker Deployment

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 7860

CMD ["python", "main.py"]
```

## Performance Tuning

### RAG Performance
- Adjust `chunk_size` and `chunk_overlap` in configuration
- Tune `top_k_retrieval` based on content size
- Enable/disable reranking based on accuracy needs
- Adjust `similarity_threshold` for precision/recall balance

### Caching
- Query results are cached automatically
- Clear cache via API when documents are updated
- Configure cache TTL in application config

### Session Management
- Adjust session timeout based on usage patterns
- Configure max sessions based on memory constraints
- Use Redis for session storage in high-traffic scenarios

## Troubleshooting

### Common Issues

1. **Import Errors:**
   - Ensure virtual environment is activated
   - Install all requirements: `pip install -r requirements.txt`

2. **Vector Store Issues:**
   - Delete `data/vector_store` folder and restart
   - Set `REBUILD_INDEX=true` environment variable

3. **API Token Issues:**
   - Verify HF_TOKEN is set correctly
   - Check token permissions on Hugging Face

4. **Memory Issues:**
   - Reduce `chunk_size` and `top_k_retrieval`
   - Use `faiss-cpu` instead of `faiss-gpu`

### Logging

Logs are written to:
- Console (always)
- File (if `LOG_FILE` environment variable is set)

Log levels: DEBUG, INFO, WARNING, ERROR, CRITICAL

## Contributing

1. Follow the existing code structure and patterns
2. Add type hints to all functions
3. Include docstrings for modules, classes, and functions
4. Add tests for new functionality
5. Update documentation for any API changes

## License

This project is developed for the University of the East. Please refer to the university's policies regarding code usage and distribution.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the logs for detailed error information
3. Check the health endpoint for system status
4. Contact the development team with specific error details
