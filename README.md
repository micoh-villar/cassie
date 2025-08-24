---
title: CASSIE
emoji: 🤖
colorFrom: purple
colorTo: pink
sdk: docker
pinned: false
---

# CASSIE - BPI Loan Assistant

CASSIE (Conversational AI for Smart Service and Intelligent Engagement) is an intelligent chatbot designed to assist users with BPI (Bank of the Philippine Islands) loan-related queries and information.

## Features

- **Intelligent Loan Assistance**: Provides accurate information about BPI loan products, requirements, and processes
- **RAG-Powered Responses**: Uses Retrieval-Augmented Generation to provide contextually relevant answers
- **Natural Language Processing**: Understands and responds to natural language queries about loans
- **Real-time Chat Interface**: Modern, responsive web interface for seamless user interaction
- **Session Management**: Maintains conversation context for better user experience

## Technology Stack

- **Backend**: Flask (Python)
- **AI/ML**: Google Gemini API, LangChain, FAISS
- **Frontend**: HTML5, CSS3, JavaScript
- **Vector Database**: FAISS for efficient document retrieval
- **Embeddings**: Sentence Transformers for semantic search

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd eastella
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv venv
   # On Windows
   .\venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   FLASK_DEBUG=true
   FLASK_HOST=0.0.0.0
   FLASK_PORT=7860
   ```

5. **Prepare documents**
   Place your BPI loan-related documents (PDFs, text files) in the `documents/` directory.

## Usage

1. **Start the application**
   ```bash
   python main.py
   ```

2. **Access the web interface**
   Open your browser and navigate to `http://localhost:7860`

3. **Start chatting**
   Click the chat button and ask questions about BPI loans!

## Configuration

The application can be configured through environment variables:

- `GEMINI_API_KEY`: Your Google Gemini API key (required)
- `FLASK_DEBUG`: Enable debug mode (default: false)
- `FLASK_HOST`: Host address (default: 0.0.0.0)
- `FLASK_PORT`: Port number (default: 7860)
- `LOG_LEVEL`: Logging level (default: INFO)

## Project Structure

```
eastella/
├── src/
│   ├── api/           # API routes and endpoints
│   ├── core/          # Core application logic
│   ├── models/        # Data models and configuration
│   ├── services/      # Business logic services
│   └── utils/         # Utility functions
├── templates/         # HTML templates
├── static/           # CSS, JavaScript, and images
├── documents/        # Document storage for RAG
├── data/            # Vector store and processed data
├── logs/            # Application logs
└── main.py          # Application entry point
```

## API Endpoints

- `POST /api/chat`: Send a chat message and receive a response
- `GET /api/health`: Check system health status
- `GET /api/stats`: Get system statistics
- `POST /api/rebuild`: Rebuild the RAG index

## Development

### Running Tests
```bash
pytest
```

### Code Formatting
```bash
black src/
```

### Linting
```bash
flake8 src/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For support or questions, please open an issue in the GitHub repository.

---

**Note**: This application is designed specifically for BPI loan assistance. Make sure you have the appropriate BPI loan documentation in your documents directory for optimal performance.
