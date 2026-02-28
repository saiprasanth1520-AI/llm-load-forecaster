#!/bin/bash
# LLM-Based Load Forecaster - Run Script
#
# Usage:
#   ./run.sh                    # Run with default settings
#   ./run.sh --docker           # Run using Docker
#   ./run.sh --models chronos   # Run specific models
#
# Environment Variables:
#   OPENAI_API_KEY - Required for LLMTime models

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}LLM-Based Load Forecaster${NC}"
echo -e "${GREEN}========================================${NC}"

# Check for Docker mode
USE_DOCKER=false
MODELS=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --docker)
            USE_DOCKER=true
            shift
            ;;
        --models)
            MODELS="--models $2"
            shift 2
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

# Check environment - API Keys
echo -e "${GREEN}Checking API Keys...${NC}"

if [ -z "$OPENAI_API_KEY" ]; then
    echo -e "${YELLOW}  OPENAI_API_KEY: Not set (GPT models will be skipped)${NC}"
else
    echo -e "${GREEN}  OPENAI_API_KEY: Set${NC}"
fi

if [ -z "$ANTHROPIC_API_KEY" ]; then
    echo -e "${YELLOW}  ANTHROPIC_API_KEY: Not set (Claude models will be skipped)${NC}"
else
    echo -e "${GREEN}  ANTHROPIC_API_KEY: Set${NC}"
fi

if [ -z "$GOOGLE_API_KEY" ]; then
    echo -e "${YELLOW}  GOOGLE_API_KEY: Not set (Gemini models will be skipped)${NC}"
else
    echo -e "${GREEN}  GOOGLE_API_KEY: Set${NC}"
fi

if [ -z "$GROQ_API_KEY" ]; then
    echo -e "${YELLOW}  GROQ_API_KEY: Not set (LLaMA models will be skipped)${NC}"
else
    echo -e "${GREEN}  GROQ_API_KEY: Set${NC}"
fi
echo ""

if [ "$USE_DOCKER" = true ]; then
    echo -e "${GREEN}Running with Docker...${NC}"

    # Build the image
    echo "Building Docker image..."
    docker build -t llm-load-forecaster:latest .

    # Run the container with all API keys
    echo "Running forecaster..."
    docker run --rm \
        -e OPENAI_API_KEY="${OPENAI_API_KEY}" \
        -e ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY}" \
        -e GOOGLE_API_KEY="${GOOGLE_API_KEY}" \
        -e GROQ_API_KEY="${GROQ_API_KEY}" \
        -v "$(pwd)/data:/app/data:ro" \
        -v "$(pwd)/results:/app/results" \
        llm-load-forecaster:latest \
        $MODELS $EXTRA_ARGS
else
    echo -e "${GREEN}Running locally...${NC}"

    # Check Python version
    python_version=$(python3 --version 2>&1)
    echo "Python version: $python_version"

    # Check if virtual environment exists
    if [ ! -d "venv" ]; then
        echo "Creating virtual environment..."
        python3 -m venv venv
    fi

    # Activate virtual environment
    source venv/bin/activate

    # Install dependencies if needed
    if [ ! -f "venv/.installed" ]; then
        echo "Installing dependencies..."
        pip install --upgrade pip
        pip install -r requirements.txt
        touch venv/.installed
    fi

    # Run the pipeline
    echo ""
    echo -e "${GREEN}Starting forecasting pipeline...${NC}"
    python main.py $MODELS $EXTRA_ARGS
fi

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Pipeline completed!${NC}"
echo -e "${GREEN}Results saved to: ./results/${NC}"
echo -e "${GREEN}========================================${NC}"
