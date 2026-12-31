# PDF RAG Assistant (Gemini + Embeddings)

A lightweight cross-lingual Retrieval-Augmented Generation (RAG) web app built with Python, Google Gemini API, and Gradio.

## Features
- Upload and index any PDF document with paragraph-based chunking
- Semantic search using `gemini-embedding-001` and cosine similarity
- Configurable similarity threshold slider to reduce hallucinations
- Source page citation for every generated answer
- Cross-lingual support (e.g., query English PDFs in Turkish)

## Setup
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"
python app.py
