# Use lightweight Python 3.13 slim base image
FROM python:3.13.15-slim

# Set working directory and copy frontend files into container
WORKDIR /app
COPY . .

# Upgrade pip and install pinned Streamlit + Requests packages
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Launch Streamlit on port 8501 bound to all interfaces with XSRF disabled for Codespaces
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false"]
