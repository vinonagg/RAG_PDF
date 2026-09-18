# Enterprise RAG PDF Chat

## Executive summary

A focused **Retrieval-Augmented Generation (RAG)** application demonstrating document-grounded question answering with Python, LangChain, OpenAI embeddings, FAISS and Streamlit.

## Architecture

```text
PDF
 ↓
Text Extraction
 ↓
Chunking
 ↓
OpenAI Embeddings
 ↓
FAISS Vector Store
 ↓
Semantic Retrieval
 ↓
LLM Response
 ↓
Retrieved Source Context
```

## Capabilities

- PDF ingestion
- Recursive text chunking
- `text-embedding-3-small` embeddings
- FAISS vector search
- Grounded question answering
- Retrieved-context display
- Streamlit interface

## Enterprise relevance

This project demonstrates the core retrieval layer behind knowledge assistants. An enterprise implementation would extend it with access controls, document-level permissions, citation validation, evaluation datasets, retrieval metrics, observability and model/version governance.

## Run locally

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create `.env` with your own OpenAI API key, then:

```bash
streamlit run RAG_PDF.py
```

Never commit API keys or `.env` files.

## Portfolio positioning

> **A practical RAG foundation for building document-grounded enterprise knowledge assistants.**
