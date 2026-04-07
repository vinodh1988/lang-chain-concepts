# Topic 05: Realistic RAG Patterns

This topic moves past toy retrieval and demonstrates patterns closer to production support and knowledge-assistant systems.

## Suggested Order

1. `05_rag_basics.py`
   Basic single-query retrieval.
2. `05_01_query_rewriting.py`
   Rewrite ambiguous follow-up questions into standalone retrieval queries.
3. `05_02_multi_query_retrieval.py`
   Generate multiple search queries and merge results for better recall.
4. `05_03_metadata_filtered_rag.py`
   Apply business filters like product or audience before answering.
5. `05_04_answer_with_citations.py`
   Return answers with source-backed citations.
6. `05_05_retrieval_grading.py`
   Grade retrieved documents for relevance before using them.
7. `05_06_conversational_rag.py`
   Combine history-aware question rewriting with grounded retrieval.

## Why These Are More Realistic

- They work with metadata, not just raw chunks.
- They handle ambiguous user questions.
- They improve recall and precision separately.
- They surface sources instead of unsupported answers.
- They show how to reject or trim weak retrieval results.
