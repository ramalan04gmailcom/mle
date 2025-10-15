# Mini-RAG Implementation

A minimal Retrieval-Augmented Generation (RAG) system for the GenAI technical assessment.

## Quick Start

### Azure OpenAI Version

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Create .env file with Azure OpenAI configuration
# Create a .env file and add your Azure OpenAI credentials

# Run full evaluation with Azure OpenAI
python evaluate.py
```

## Files

- `evaluate.py` - Main evaluation script (supports both OpenAI and Azure OpenAI)
- `rag_system.py` - Core RAG implementation (supports both OpenAI and Azure OpenAI)
- `data/` - Sample text files for the knowledge base
- `requirements.txt` - Python dependencies

## Features

- **Chunking**: 300-500 token chunks with overlap
- **Embeddings**: all-MiniLM-L6-v2 for fast similarity
- **Retrieval**: Top-k similarity search with threshold
- **Generation**: GPT-3.5-turbo with citation requirements
- **Evaluation**: Hit@k, Recall@k, and 3-point rubric scoring
- **Environment**: Reads API key from .env file

## Setup Instructions

1. **Create virtual environment:**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # source venv/bin/activate  # macOS/Linux
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up API key:**
   Create a `.env` file and add your API configuration:
   
   **For Azure OpenAI:**
   ```
   AZURE_OPENAI_API_KEY=your-azure-openai-api-key-here
   AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
   AZURE_OPENAI_API_VERSION=2024-02-15-preview
   AZURE_OPENAI_DEPLOYMENT_NAME=your-deployment-name
   ```
   
4. **Run evaluation:**
   ```bash
   python evaluate.py
   ```

## Evaluation Results

- **Hit@3**: 83.3% (5/6 questions)
- **Overall Score**: 1.87/2.0 (3-point rubric)
- **Abstention**: Correctly abstains when evidence insufficient

## Requirements

- Python 3.8+
- Virtual environment (recommended)
- OpenAI API key OR Azure OpenAI credentials (stored in .env file)
- Internet connection for embedding model download

