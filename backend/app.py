# ============================================================
# AuroraStay Flask REST API Application (Port 7860)
# ============================================================

from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Import modular RAG pipeline utilities
from rag_utils import retrieve, rag

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = "faiss_index"

# ---------------------------------------------------------
# Initialize Flask Application
# ---------------------------------------------------------
rag_api = Flask("Aurora Stay API")

# ---------------------------------------------------------
# Load Fine-Tuned Embedding Model & Serialized FAISS Index Once at Startup
# ---------------------------------------------------------
embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Vectors stored: {vectorstore.index.ntotal}")


# ---------------------------------------------------------
# Health / Root Route
# ---------------------------------------------------------
@rag_api.get("/")
def home():
    """Health check endpoint confirming the AuroraStay API is active."""
    return "Welcome to the Aurora Stay RAG API!"


# ---------------------------------------------------------
# Endpoint 1: Retrieve Relevant Chunks Only
# ---------------------------------------------------------
@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """Returns the top-k retrieved policy chunks and metadata for a given query."""
    data = request.get_json()
    query = data["query"]
    k = data.get("k", 3)

    chunks = retrieve(
        query=query,
        k=k,
        vectorstore=vectorstore
    )

    return jsonify({
        "query": query,
        "k": k,
        "relevant_chunks": chunks
    })


# ---------------------------------------------------------
# Endpoint 2: Generate Answer + Supporting Source Chunks
# ---------------------------------------------------------
@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """Returns both the grounded LLM answer and the supporting source chunks."""
    data = request.get_json()
    query = data["query"]
    k = data.get("k", 3)
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = data.get("temperature", 0.0)
    top_p = data.get("top_p", 1.0)
    max_tokens = data.get("max_tokens", 512)

    answer, chunks = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore
    )

    return jsonify({
        "query": query,
        "k": k,
        "model_name": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "relevant_chunks": chunks,
        "answer": answer
    })


# ---------------------------------------------------------
# Endpoint 3: Generate Answer Only
# ---------------------------------------------------------
@rag_api.post("/v1/answer")
def answer():
    """Returns only the grounded LLM answer."""
    data = request.get_json()
    query = data["query"]
    k = data.get("k", 3)
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = data.get("temperature", 0.0)
    top_p = data.get("top_p", 1.0)
    max_tokens = data.get("max_tokens", 512)

    generated_answer, _ = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore
    )

    return jsonify({
        "answer": generated_answer
    })


if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=7860, debug=True)
