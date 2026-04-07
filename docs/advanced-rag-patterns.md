# Advanced RAG Patterns

This project now includes more realistic RAG examples than simple "embed one file and ask one question" flows.

## Included Patterns

### 1. Query Rewriting
Use when the user asks a short follow-up like "What about SSO?" and the retriever needs a standalone query.

### 2. Multi-Query Retrieval
Use when one phrasing may miss relevant documents. Generate several query variants, retrieve for each, and merge results.

### 3. Metadata-Filtered Retrieval
Use when the answer should be constrained by product, customer tier, audience, region, or document type.

### 4. Citation-Backed Answers
Use when answers need traceability. The assistant answers only from context and cites source documents.

### 5. Retrieval Grading
Use when top-k retrieval is noisy. Grade retrieved documents for relevance before answering.

### 6. Conversational RAG
Use when a user asks follow-up questions in chat. Rewrite the latest turn into a standalone retrieval question, then answer using grounded context.

## Why This Is More Realistic

Real systems usually need to optimize both recall and precision:
- Query rewriting and multi-query retrieval improve recall.
- Metadata filters and grading improve precision.
- Citations improve trust and debuggability.
- Conversational RAG matches actual support and assistant workflows.
