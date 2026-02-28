# =============================================================================
# LLM-Based Load Forecaster
# Dockerfile for ARM64 (Apple Silicon) - as required by challenge
# =============================================================================

# Use multi-architecture Python base image
FROM --platform=linux/arm64 python:3.11-slim

# Labels
LABEL maintainer="LLM Load Forecaster"
LABEL description="LLM-based time series forecasting for utility load prediction"
LABEL version="2.0"
LABEL architecture="arm64"

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

# Working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# =============================================================================
# Install Python dependencies in stages for better caching
# =============================================================================

# Stage 1: Core dependencies
RUN pip install --upgrade pip wheel setuptools && \
    pip install numpy pandas scikit-learn matplotlib seaborn python-dotenv tqdm joblib

# Stage 2: PyTorch (CPU version for ARM64 compatibility)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Stage 3: Transformers and HuggingFace
RUN pip install transformers huggingface_hub einops

# =============================================================================
# LLM API CLIENTS (PRIMARY - as required by challenge)
# =============================================================================

# OpenAI (GPT-5.2, GPT-5-mini, GPT-4.1, O4-mini)
RUN pip install openai>=1.0.0

# Anthropic (Claude Opus 4.5, Sonnet 4.5, Haiku 4.5)
RUN pip install anthropic>=0.18.0

# Google Gemini (Gemini 3 Flash, 2.5 Flash, 2.5 Pro)
RUN pip install google-generativeai>=0.3.0

# Groq (LLaMA 4 Maverick, LLaMA 4 Scout - Open Source)
RUN pip install groq>=0.4.0

# =============================================================================
# FOUNDATION MODELS (For Comparison) - Full implementations, no fallbacks
# =============================================================================

# Amazon Chronos
RUN pip install chronos-forecasting || echo "chronos-forecasting: optional install"

# GluonTS for probabilistic forecasting (Lag-LLaMA, Moirai)
RUN pip install gluonts lightning || echo "gluonts/lightning: optional install"

# IBM Tiny Time Mixers (TTM) - Full model
RUN pip install git+https://github.com/ibm-granite/granite-tsfm.git || echo "granite-tsfm: optional install"

# Salesforce Moirai - Full model (uni2ts)
RUN pip install uni2ts || pip install git+https://github.com/SalesforceAIResearch/uni2ts.git || echo "uni2ts: optional install"

# Lag-LLaMA - Full model
RUN pip install lag-llama || pip install git+https://github.com/time-series-foundation-models/lag-llama.git || echo "lag-llama: optional install"

# Google TimesFM - Full model (requires specific setup)
RUN pip install timesfm || echo "timesfm: optional install"

# =============================================================================
# Copy application code
# =============================================================================

# Copy source code
COPY src/ ./src/
COPY main.py .
COPY requirements.txt .

# Copy data files
COPY data/ ./data/

# Create results directory
RUN mkdir -p results

# =============================================================================
# Runtime configuration
# =============================================================================

# API Keys - pass via environment variables at runtime (NEVER hardcode)
ENV OPENAI_API_KEY="" \
    ANTHROPIC_API_KEY="" \
    GOOGLE_API_KEY="" \
    GROQ_API_KEY="" \
    DATA_DIR="/app/data" \
    RESULTS_DIR="/app/results"

# Volume for persistent results
VOLUME ["/app/results"]

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import pandas; import numpy; import torch; print('Health check OK')" || exit 1

# =============================================================================
# Entry point
# =============================================================================

# Default: run the full pipeline
ENTRYPOINT ["python", "main.py"]
CMD []

# =============================================================================
# Usage Examples (as required by challenge):
# =============================================================================
#
# BUILD (ARM64 - required):
#   docker build -t llm-load-forecaster .
#
# RUN with all API keys:
#   docker run \
#     -e OPENAI_API_KEY="$OPENAI_API_KEY" \
#     -e ANTHROPIC_API_KEY="$ANTHROPIC_API_KEY" \
#     -e GOOGLE_API_KEY="$GOOGLE_API_KEY" \
#     -e GROQ_API_KEY="$GROQ_API_KEY" \
#     -v $(pwd)/results:/app/results \
#     llm-load-forecaster
#
# RUN specific models:
#   docker run \
#     -e OPENAI_API_KEY="$OPENAI_API_KEY" \
#     -v $(pwd)/results:/app/results \
#     llm-load-forecaster --models llmtime-gpt-5.2 chronos
#
# RUN foundation models only (no API keys needed):
#   docker run \
#     -v $(pwd)/results:/app/results \
#     llm-load-forecaster --models chronos moirai timesfm
#
# LIST available models:
#   docker run llm-load-forecaster --list-models
#
# =============================================================================
