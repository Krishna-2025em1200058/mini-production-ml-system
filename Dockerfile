# Production Container Definition for Financial Fraud Inference Microservice
FROM python:3.12-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install pinned dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source and artifacts
COPY src/ ./src/
COPY serving/ ./serving/
COPY predict_batch.py .
COPY artifacts/best_model.joblib ./artifacts/best_model.joblib
COPY artifacts/scaler.joblib ./artifacts/scaler.joblib
COPY artifacts/model_metadata.json ./artifacts/model_metadata.json

# Expose API port
EXPOSE 8000

# Health check probe
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Launch microservice via Uvicorn
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
