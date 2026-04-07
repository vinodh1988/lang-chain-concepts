# Term Insurance Agent (Flask + FAISS + Memory + Tools)

This project is a standalone example of a scoped term-insurance chat agent using:

- Local FAISS vector store for FAQ and plan retrieval
- Tool calling for premium calculation and plan lookup
- Session memory so follow-up questions work
- Strict scope control to avoid non-insurance answers

## Features

- Agent chooses between tools and vector retrieval:
  - `premium_calculator` for quote-style questions
  - `plan_details` for plan-specific details
  - `term_kb_search` for FAQ/knowledge lookup from FAISS
- Per-session memory stored in server session history
- Out-of-scope guardrail responses
- Flask web UI + JSON API

## Project structure

- `app.py` - Flask app and agent logic
- `data/term_insurance_kb.txt` - local term insurance knowledge base
- `vector_store/` - persisted FAISS index (created at runtime)

## Setup

1. Create and activate a virtual environment
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create environment file and set values:

```bash
copy .env.example .env
```

Set `OPENAI_API_KEY` and `FLASK_SECRET_KEY` in `.env`.

## Run

```bash
python app.py
```

Open http://127.0.0.1:5000

## API

- `POST /api/chat` with JSON body:

```json
{
  "message": "I am 32, non-smoker, need 1 crore cover for 25 years. Estimate premium?"
}
```

- `POST /api/reset` clears session memory.
