# Local RAG Example (Separate Project)

This is a standalone mini-project that demonstrates simple RAG with a **local** persistent vector store.

## What it does

- Reads a small local knowledge base text file
- Splits it into chunks
- Builds and persists a Chroma vector store on disk
- Reuses the existing vector store on future runs
- Retrieves top matching chunks for a query

## Project structure

- `data/knowledge_base.txt` - local source text
- `src/main.py` - build + query script
- `vector_store/` - local persisted embeddings (created at runtime)

## Setup

1. Create and activate a virtual environment
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

Build (or rebuild) the local vector store and ask a question:

```bash
python src/main.py --rebuild --query "How can I reset my password?"
```

Query using the already persisted local vector store:

```bash
python src/main.py --query "What is your refund policy?"
```

If you do not pass `--query`, a default query is used.
