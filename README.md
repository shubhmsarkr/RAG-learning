# RAG Learning Project

A basic Retrieval-Augmented Generation (RAG) ingestion and retrieval pipeline built with LangChain, ChromaDB, and Gemini embeddings (`gemini-embedding-001`).

## Files
- `ingestion_pipeline.py` — loads `.txt` files from `docs/`, splits them into chunks, generates embeddings, and stores them in `db/chroma_db`.
- `retrieval_pipeline.py` — opens the local ChromaDB store and retrieves the top matching chunks for a query.
- `docs/` — sample text documents.

## Setup & Run
1. Create and activate a virtual environment:
   ```cmd
   python -m venv myenv
   myenv\Scripts\activate.bat