# Use lightweight Python 3.13 slim base image for smaller container footprint
FROM python:3.13.15-slim

# Set container working directory and copy all backend files + serialized faiss_index
WORKDIR /app
COPY . .

# Upgrade pip and install CPU-only PyTorch to avoid multi-GB CUDA overhead
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir \
    torch \
    --index-url https://pytorch.org

# Install pinned Python backend dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download and cache the fine-tuned embedding model inside the Docker image
ENV HF_HOME=/app/huggingface
RUN python -c "\
from langchain_huggingface import HuggingFaceEmbeddings; \
HuggingFaceEmbeddings( \
    model_name='HarishMaths/Hotel-Policy-Embedding', \
    model_kwargs={'device': 'cpu'}, \
    encode_kwargs={'normalize_embeddings': True} \
)"

# Enforce offline Hugging Face mode at runtime for fast, reliable container startup
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_OFFLINE=1

# Serve the Flask application via Gunicorn on port 7860
CMD ["gunicorn", "-w", "1", "--timeout", "120", "-b", "0.0.0.0:7860", "app:rag_api"]
