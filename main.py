import os
import requests
from flask import Flask, jsonify, request, render_template
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFDirectoryLoader
from langchain_community.llms import HuggingFaceHub
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from langchain.llms import LlamaCpp
from huggingface_hub import whoami
from llama_cpp import Llama

# Define the download URL and local path
download_link = "https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.1-GGUF/resolve/main/mistral-7b-instruct-v0.1.Q4_K_M.gguf"
model_filename = "mistral-7b-instruct-v0.1.Q4_K_M.gguf"
model_local_path = os.path.join(os.getcwd(), model_filename)

app = Flask(__name__)

# Function to download the model if not already present
def download_model():
    if not os.path.exists(model_local_path):
        print(f"Downloading model from {download_link}...")
        response = requests.get(download_link)
        if response.status_code == 200:
            with open(model_local_path, "wb") as f:
                f.write(response.content)
            print(f"Model downloaded and saved to {model_local_path}")
        else:
            print("Failed to download the model.")

# Call the download function to ensure the model is available
download_model()

# Configure PDF directory dynamically for deployment
dirname = os.path.dirname(__file__)
pdf_dir = dirname  # Assuming PDFs are in 'pdfs' folder

# Ensure that the PDF directory exists
if not os.path.exists(pdf_dir):
    os.makedirs(pdf_dir)

# Load PDF documents and prepare the question-answering system
loader = PyPDFDirectoryLoader(pdf_dir)  # Change the loader to dynamically look in 'pdfs'
data = loader.load()

# Split the text into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=500)
text_chunks = text_splitter.split_documents(data)

# Create embeddings and vector store
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = FAISS.from_documents(text_chunks, embedding=embeddings)

# Initialize LlamaCpp model
llm = LlamaCpp(
    streaming=True,
    model_path=model_local_path,  # Path to the downloaded model
    temperature=0.75,
    top_p=1,
    verbose=True,
    n_ctx=4096
)

# Create QA chain
QA = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vector_store.as_retriever(search_kwargs={"k": 2}),
)

def generate_EASTella_response(user_query):
    result = QA({'query': user_query})
    return result['result']

@app.route("/home")
@app.route("/")
def home():
    return render_template(
        "home.html"
    )  # Ensure you have home.html in the templates directory

@app.route("/ask", methods=["POST"])
def ask():
    user_input = request.json.get("query")
    if user_input:
        response = generate_EASTella_response(user_input)
        return jsonify({"answer": response})
    return jsonify({"answer": "Sorry, I couldn't understand that."})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=True)
