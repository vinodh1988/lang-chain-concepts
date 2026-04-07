# FAISS RAG Chat App With Memory (Separate Project)

This is a standalone mini-project for RAG using a **local FAISS vector store** and an **interactive chat UI** with conversation memory.

## Features

- Local FAISS index persisted on disk
- Retrieval over local knowledge base text
- Streamlit interactive chat interface
- Memory concept via session-based conversation history
- Rebuild index button from UI

## Project structure

- `app.py` - Streamlit chat app
- `data/knowledge_base.txt` - local source text
- `vector_store/` - persisted FAISS index (created at runtime)

## Setup

1. Create virtual environment and activate it
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment variables:

```bash
copy .env.example .env
```

Update `.env` with a valid `OPENAI_API_KEY`.

## Run

```bash
streamlit run app.py
```

## Notes

- The FAISS index is stored locally in `vector_store/faiss_index`.
- Use the sidebar button to clear chat memory.
- Use the sidebar button to rebuild the vector index from local data.
