# 📄 RAG PDF Chat using LangChain & Streamlit

A Retrieval-Augmented Generation (RAG) application that allows users to upload a PDF, generate embeddings using OpenAI, store them in a FAISS vector database, and ask questions grounded in the uploaded document.

## Features

- Upload PDF documents
- Automatic text extraction
- Chunking with RecursiveCharacterTextSplitter
- OpenAI `text-embedding-3-small` embeddings
- FAISS vector database
- Semantic search
- GPT-powered question answering
- Displays retrieved source chunks

## Tech Stack

- Python
- Streamlit
- LangChain
- OpenAI
- FAISS
- PyPDF

## Installation

```bash
git clone https://github.com/<your-username>/RAG-PDF-Chat.git
cd RAG-PDF-Chat

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file:

```text
OPENAI_API_KEY=your_api_key_here
```

Run:

```bash
streamlit run RAG_PDF.py
```

## Demo

1. Upload a PDF.
2. Wait for indexing.
3. Ask questions.
4. View the generated answer and retrieved document chunks.
