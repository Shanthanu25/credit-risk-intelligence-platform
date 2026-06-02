
FROM python:3.11-slim
 
# System dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*
 
WORKDIR /app
 
# Install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
 
# Copy source code
COPY src/ ./src/
COPY sql/ ./sql/
COPY notebooks/ ./notebooks/
COPY .env.example .env.example
 
# Create necessary directories
RUN mkdir -p /app/data /app/models /app/documents
 
# Expose Streamlit port
EXPOSE 8501
 
# Healthcheck
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1
 
# Entry point – runs the Streamlit UI
CMD ["streamlit", "run", "src/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
 