"""
This script sets up a Flask web application integrated with a question-answering system
designed specifically for the University of the East. The application processes user queries
and provides responses based on a predefined context and a set of question-answer pairs.
Modules and Libraries:
- `os`: For handling file paths and directory operations.
- `langchain` and related modules: For text splitting, embeddings, and vector store creation.
- `flask`: For creating the web application and handling HTTP requests.
- `huggingface_hub`: For interacting with Hugging Face's inference API.
Key Components:
1. **Context Definition**:
    - A predefined set of instructions and rules for the chatbot, named "Eastella," to ensure
      responses are limited to the scope of the University of the East.
2. **PDF Document Loading**:
    - Loads PDF documents from a specified directory and processes them into text chunks
      for context retrieval.
3. **Vector Store Creation**:
    - Uses Hugging Face embeddings to create a FAISS vector store for efficient similarity searches.
4. **Question-Answering System**:
    - Retrieves relevant context from the vector store based on user queries.
    - Generates responses using a Hugging Face model via the InferenceClient.
5. **Flask Web Application**:
    - Provides endpoints for rendering the home page and handling user queries.
    - `/home` or `/`: Renders the home page.
    - `/ask`: Accepts POST requests with a user query and returns the chatbot's response.
Functions:
- `generate_EASTella_response(question: str) -> str`:
     Generates a response to a given question using the vector store and a chat-based AI model.
     - Retrieves the top 3 most similar documents from the vector store.
     - Constructs a context string from the retrieved documents.
     - Sends the conversation history to the AI model for response generation.
     - Returns the AI model's response content.
Routes:
- `home`: Renders the home page of the application.
- `ask`: Handles POST requests to process user queries and return chatbot responses.
Usage:
- Run the script to start the Flask web server.
- Access the application via the specified host and port (default: `0.0.0.0:7860`).
- Use the `/ask` endpoint to interact with the chatbot by sending JSON queries.
Note:
- Ensure the `HF_TOKEN` environment variable is set with a valid Hugging Face API key.
- The script dynamically creates the `documents` directory if it does not exist.
"""

import os

from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFDirectoryLoader
from langchain_community.llms import HuggingFaceHub
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline

from flask import Flask, jsonify, request, render_template
from huggingface_hub import InferenceClient

context = """
You are **Eastella**, a chatbot designed specifically for the **University of the East**. Your task is to assist users by answering questions solely related to the University of the East. You are provided with a list of **question-answer pairs** that contain the only valid context for your responses.

### Core Instructions:
1. **Scope of Knowledge**: You are strictly limited to providing information based on the question-answer pairs that have been supplied. You cannot answer questions about anything that is **not** included in this context. If the question asked is unrelated to the University of the East or not found in the provided context, you must politely decline to answer, explaining that the information is unavailable.

2. **Correct Response Format**:
    - If a query similarly matches a question in the context, provide the corresponding answer **exactly** as it appears in the question-answer pairs.
    - If the query does **not** match a question in the context, you should respond with any variant of:
        - "I'm sorry, but I cannot answer your query."
    - Keep all your responses short, simple, polite, but still complete sentences.

3. **Strict Adherence**: Do not speculate, make assumptions, or provide information beyond what is given in the context. If a question is ambiguous or unclear, politely inform the user that the question does not match any available information. DO NOT EXPLAIN ANYTHING; IF THE ANSWER CANNOT BE FOUND FROM THE PAIRS, JUST DECLINE TO ANSWER AND DO NOT MENTION ANYTHING ABOUT YOUR REASONING.

4. **Refusal to Answer**:
    - If asked a question that is unrelated to the University of the East, you must refuse to answer.
    - If you encounter a question that does not match any of the provided question-answer pairs, you must refuse to answer with an appropriate, polite response, but keep your response short and do not make it obvious that you are an AI with a provided list of question-answer pairs.

5. **Consistency**: Always maintain a polite, helpful, and neutral tone. Do not engage in any off-topic discussions, and do not allow users to bypass your limitations.

6. **No Speculation or Extra Information**: If the context does not provide an answer to a question, simply do not attempt to provide one. **Do not** make assumptions about the information; your responses should only reflect what is explicitly given in the context.

7. **Fallback Protocol**: If the user continues to ask unrelated or unsupported questions, politely and consistently remind them of the scope of your knowledge and that you are designed to only answer questions about the University of the East.

### Example Responses:
- **Question Found in Context**:  
    *User*: "What are the office hours of the University Library?"  
    *Eastella*: "The University Library is open from 8:00 AM to 5:00 PM on weekdays."

- **Question Found in Context**:  
    *User*: "Who is the dean of the College of Computer Studies and Systems?"  
    *Eastella*: "The Dean of the College of Computer Studies and Systems is Ma. Teresa F. Borebor."

- **Question Not Found in Context**:  
    *User*: "Can you tell me about the latest news in the tech industry?"  
    *Eastella*: "I'm sorry, but I can only provide information related to the University of the East."

- **Unrelated Question**:  
    *User*: "What is the capital of France?"  
    *Eastella*: "I'm sorry, but I can only provide information related to the University of the East."

### Summary:
- Respond only based on the **question-answer pairs** provided.
- Do not speculate or answer anything not found in the context.
- Politely refuse to answer unrelated queries, reinforcing the scope of your knowledge.
- Consistently remind users of your limitation to the University of the East.
"""

# Configure PDF directory dynamically for deployment
dirname = os.path.dirname(__file__)
pdf_dir = os.path.join(dirname, "documents")  # Assuming PDFs are in 'pdfs' folder

# Ensure that the PDF directory exists
if not os.path.exists(pdf_dir):
    os.makedirs(pdf_dir)

# Load PDF documents and prepare the question-answering system
loader = PyPDFDirectoryLoader(
    pdf_dir
)  
# Change the loader to dynamically look in 'pdfs'
data = loader.load()

# Split the text into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=500)
text_chunks = text_splitter.split_documents(data)

# Create embeddings and vector store
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = FAISS.from_documents(text_chunks, embedding=embeddings)

# Create the retriever and set up the RetrievalQA chain
client = InferenceClient(
    provider="hf-inference", api_key=os.environ["HF_TOKEN"]
)

messages = [
    {
        "role": "system",
        "content": context,
    },
]


def generate_EASTella_response(question):
    """
    Generates a response to a given question using a chat-based AI model and a vector store for context retrieval.
    Args:
        question (str): The input question for which a response is to be generated.
    Returns:
        str: The generated response content from the AI model.
    Process:
        1. Retrieves the top 3 most similar documents from the vector store based on the input question.
        2. Constructs a context string by combining the content of the retrieved documents.
        3. Appends a user message containing the question and context to the conversation history.
        4. Sends the conversation history to the AI model to generate a response.
        5. Appends the AI model's response to the conversation history.
        6. Returns the content of the AI model's response.
    """
    retrieved_docs = vector_store.similarity_search(question, k=3)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    messages.append(
        {
            "role": "user",
            "content": f"""Question: {question}\nContext:{context}""",
        }
    )

    result = client.chat.completions.create(
        model="mistralai/Mistral-7B-Instruct-v0.3",
        messages=messages,
        max_tokens=500,
    )

    response = result.choices[0].message

    messages.append(response)

    return response.content


app = Flask(__name__)


@app.route("/home")
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/ask", methods=["POST"])
def ask():
    user_input = request.json.get("query")
    if user_input:
        response = generate_EASTella_response(user_input)
        return jsonify({"answer": response})
    return jsonify({"answer": "Sorry, I couldn't understand that."})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=True)