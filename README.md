# LangChain Complete Concepts Project (OpenAI + Gemini)

This project is a practical, concept-by-concept LangChain learning kit.
It covers the major building blocks used in real LLM applications and keeps API keys in `.env` as requested.

## What You Get

- Environment setup and key management
- Prompt engineering with templates
- Model invocation (OpenAI and Gemini)
- Output parsing and structured output
- Chains and LCEL composition
- Conversation memory and session history
- RAG with embeddings + vector search
- Tool calling and agents
- Multi-model routing
- LangGraph state workflows
- Callbacks and observability
- Streaming, async execution, and validation guardrails

## Project Structure

```text
lang-chain/
  .env
  .env.example
  .gitignore
  requirements.txt
  README.md
  data/
    langchain_intro.txt
  docs/
    langchain-concepts.md
    prompting-techniques-zero-cot-fewshot.md
  src/
    common/
      config.py
      models.py
    topic_00_environment/
      00_env_check.py
    topic_00_01_prompting_techniques/
      README.md
      00_01_zero_shot_prompting.py
      00_02_chain_of_thought_prompting.py
      00_03_few_shot_prompting.py
    topic_01_prompts_and_models/
      README.md
      01_00_prompts_and_models.py
      01_01_prompt_template_basics.py
      01_02_messages_prompt_roles.py
      01_03_provider_switching.py
    topic_02_structured_output/
      README.md
      02_00_output_parsers_and_structured.py
      02_01_pydantic_schema_basics.py
      02_02_multiple_fields_extractor.py
      02_03_validation_with_schema.py
      02_04_optional_fields_and_defaults.py
      02_05_nested_schema_and_lists.py
      02_06_post_validation_loop.py
    topic_03_chains_and_lcel/
      README.md
      03_00_chains_and_lcel.py
      03_01_simple_chain.py
      03_02_chain_with_preprocessing.py
      03_03_chain_reuse.py
      03_04_batch_processing.py
      03_05_parallel_generation.py
      03_06_branching_by_difficulty.py
      03_07_passthrough_assign.py
      03_08_multi_step_composition.py
      03_09_async_chain.py
    topic_04_memory_and_chat_history/
      README.md
      04_memory_and_chat_history.py
      04_00_memory_with_history_wrapper.py
      04_01_session_isolation.py
      04_02_windowed_history.py
      04_03_manual_history_injection.py
      04_04_summarized_memory.py
      04_05_file_backed_memory.py
      04_06_entity_memory_profile.py
      04_07_async_memory_chat.py
    topic_05_rag_basics/
      README.md
      rag_shared.py
      05_rag_basics.py
      05_01_query_rewriting.py
      05_02_multi_query_retrieval.py
      05_03_metadata_filtered_rag.py
      05_04_answer_with_citations.py
      05_05_retrieval_grading.py
      05_06_conversational_rag.py
    topic_06_tools_and_agents/
      06_tools_and_agents.py
    topic_07_router_multi_model/
      07_router_multi_model.py
    topic_08_langgraph_intro/
      08_langgraph_intro.py
    topic_09_callbacks_observability/
      09_callbacks_observability.py
    topic_10_streaming_and_async/
      10_streaming_and_async.py
    topic_11_guardrails_validation/
      11_guardrails_validation.py
```

The old flat files remain for compatibility, but the topic folders above are now the main learning path.

## Environment Keys

Your keys are managed in `.env`:

- `OPENAI_API_KEY`
- `GOOGLE_API_KEY` (Gemini)
- Optional alias: `OPEN_API_KEY`

You can switch default provider using:

- `DEFAULT_PROVIDER=openai`
- `DEFAULT_PROVIDER=gemini`

## Quick Start (Windows PowerShell)

1. Create and activate virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Fill keys in `.env`.

4. Run environment check:

```powershell
python src/00_env_check.py
```

## Run Concept Demos

```powershell
python src/topic_00_environment/00_env_check.py
python src/topic_00_01_prompting_techniques/00_01_zero_shot_prompting.py
python src/topic_00_01_prompting_techniques/00_02_chain_of_thought_prompting.py
python src/topic_00_01_prompting_techniques/00_03_few_shot_prompting.py
python src/topic_01_prompts_and_models/01_00_prompts_and_models.py
python src/topic_01_prompts_and_models/01_01_prompt_template_basics.py
python src/topic_01_prompts_and_models/01_02_messages_prompt_roles.py
python src/topic_01_prompts_and_models/01_03_provider_switching.py
python src/topic_02_structured_output/02_00_output_parsers_and_structured.py
python src/topic_02_structured_output/02_01_pydantic_schema_basics.py
python src/topic_02_structured_output/02_02_multiple_fields_extractor.py
python src/topic_02_structured_output/02_03_validation_with_schema.py
python src/topic_02_structured_output/02_04_optional_fields_and_defaults.py
python src/topic_02_structured_output/02_05_nested_schema_and_lists.py
python src/topic_02_structured_output/02_06_post_validation_loop.py
python src/topic_03_chains_and_lcel/03_00_chains_and_lcel.py
python src/topic_03_chains_and_lcel/03_01_simple_chain.py
python src/topic_03_chains_and_lcel/03_02_chain_with_preprocessing.py
python src/topic_03_chains_and_lcel/03_03_chain_reuse.py
python src/topic_03_chains_and_lcel/03_04_batch_processing.py
python src/topic_03_chains_and_lcel/03_05_parallel_generation.py
python src/topic_03_chains_and_lcel/03_06_branching_by_difficulty.py
python src/topic_03_chains_and_lcel/03_07_passthrough_assign.py
python src/topic_03_chains_and_lcel/03_08_multi_step_composition.py
python src/topic_03_chains_and_lcel/03_09_async_chain.py
python src/topic_04_memory_and_chat_history/04_memory_and_chat_history.py
python src/topic_04_memory_and_chat_history/04_00_memory_with_history_wrapper.py
python src/topic_04_memory_and_chat_history/04_01_session_isolation.py
python src/topic_04_memory_and_chat_history/04_02_windowed_history.py
python src/topic_04_memory_and_chat_history/04_03_manual_history_injection.py
python src/topic_04_memory_and_chat_history/04_04_summarized_memory.py
python src/topic_04_memory_and_chat_history/04_05_file_backed_memory.py
python src/topic_04_memory_and_chat_history/04_06_entity_memory_profile.py
python src/topic_04_memory_and_chat_history/04_07_async_memory_chat.py
python src/topic_05_rag_basics/05_rag_basics.py
python src/topic_05_rag_basics/05_01_query_rewriting.py
python src/topic_05_rag_basics/05_02_multi_query_retrieval.py
python src/topic_05_rag_basics/05_03_metadata_filtered_rag.py
python src/topic_05_rag_basics/05_04_answer_with_citations.py
python src/topic_05_rag_basics/05_05_retrieval_grading.py
python src/topic_05_rag_basics/05_06_conversational_rag.py
python src/topic_06_tools_and_agents/06_tools_and_agents.py
python src/topic_07_router_multi_model/07_router_multi_model.py
python src/topic_08_langgraph_intro/08_langgraph_intro.py
python src/topic_09_callbacks_observability/09_callbacks_observability.py
python src/topic_10_streaming_and_async/10_streaming_and_async.py
python src/topic_11_guardrails_validation/11_guardrails_validation.py
```

## Concept Explanations (Short)

1. Models: The language engine that generates output.
2. Prompts: Structured input templates for predictable behavior.
3. Structured output: Force responses into typed schema (Pydantic/JSON).
4. Chains (LCEL): Compose steps like prompt -> model -> parser.
5. Memory: Preserve conversation context over turns.
6. RAG: Retrieve relevant knowledge chunks before generation.
7. Tools: External callable functions for the model.
8. Agents: Reason + choose tools dynamically.
9. Routing: Send requests to the best model by policy.
10. LangGraph: Explicit graph-based stateful orchestration.
11. Callbacks: Inspect model lifecycle and internals.
12. Streaming/Async: Better UX and concurrent workflows.
13. Guardrails: Validate outputs and enforce constraints.

## Topic 00_01: Prompting Techniques

- `topic_00_01_prompting_techniques/00_01_zero_shot_prompting.py`: Direct instruction without examples
- `topic_00_01_prompting_techniques/00_02_chain_of_thought_prompting.py`: Step-by-step reasoning style prompt
- `topic_00_01_prompting_techniques/00_03_few_shot_prompting.py`: Prompt with demonstrations for format control

Detailed comparison is in `docs/prompting-techniques-zero-cot-fewshot.md`.

## Beginner Progression For The First 3 Topics

### Topic 01: Prompts and Models

- `topic_01_prompts_and_models/01_00_prompts_and_models.py`: First prompt + model call
- `topic_01_prompts_and_models/01_01_prompt_template_basics.py`: Single template with one variable
- `topic_01_prompts_and_models/01_02_messages_prompt_roles.py`: System and human role behavior
- `topic_01_prompts_and_models/01_03_provider_switching.py`: Use the same app pattern with OpenAI and Gemini

### Topic 02: Structured Output Basics

- `topic_02_structured_output/02_00_output_parsers_and_structured.py`: Intro to typed structured output
- `topic_02_structured_output/02_01_pydantic_schema_basics.py`: Small schema with predictable fields
- `topic_02_structured_output/02_02_multiple_fields_extractor.py`: Extract several related fields at once
- `topic_02_structured_output/02_03_validation_with_schema.py`: Add schema constraints such as min/max values
- `topic_02_structured_output/02_04_optional_fields_and_defaults.py`: Work with optional values and defaults
- `topic_02_structured_output/02_05_nested_schema_and_lists.py`: Build nested objects and list fields
- `topic_02_structured_output/02_06_post_validation_loop.py`: Validate model output after generation and catch schema failures

### Topic 03: Chains and LCEL Basics

- `topic_03_chains_and_lcel/03_00_chains_and_lcel.py`: Prompt -> model -> parser flow
- `topic_03_chains_and_lcel/03_01_simple_chain.py`: Smallest useful chain
- `topic_03_chains_and_lcel/03_02_chain_with_preprocessing.py`: Add an input transformation step
- `topic_03_chains_and_lcel/03_03_chain_reuse.py`: Reuse the same model/parser across multiple chains
- `topic_03_chains_and_lcel/03_04_batch_processing.py`: Run one chain across many inputs
- `topic_03_chains_and_lcel/03_05_parallel_generation.py`: Execute two subchains in parallel
- `topic_03_chains_and_lcel/03_06_branching_by_difficulty.py`: Route to different subchains with branching
- `topic_03_chains_and_lcel/03_07_passthrough_assign.py`: Add derived fields while preserving input
- `topic_03_chains_and_lcel/03_08_multi_step_composition.py`: Feed the output of one chain into the next
- `topic_03_chains_and_lcel/03_09_async_chain.py`: Use async execution for chains

### Topic 04: Memory and Chat History

- `topic_04_memory_and_chat_history/04_00_memory_with_history_wrapper.py`: Baseline memory wrapper
- `topic_04_memory_and_chat_history/04_01_session_isolation.py`: Isolate memory by session
- `topic_04_memory_and_chat_history/04_02_windowed_history.py`: Keep only recent messages
- `topic_04_memory_and_chat_history/04_03_manual_history_injection.py`: Inject explicit history
- `topic_04_memory_and_chat_history/04_04_summarized_memory.py`: Summarize older context
- `topic_04_memory_and_chat_history/04_05_file_backed_memory.py`: Persist memory between runs
- `topic_04_memory_and_chat_history/04_06_entity_memory_profile.py`: Store user profile/entity memory
- `topic_04_memory_and_chat_history/04_07_async_memory_chat.py`: Async memory across sessions

Detailed mapping is in `docs/langchain-concepts.md`.

## Important Notes

- Never hardcode keys in code.
- `.env` is ignored by git.
- Use `.env.example` as a template for teammates.
- Real production apps should add retries, caching, eval pipelines, and stronger security checks.

## Suggested Next Extensions

- Add FastAPI endpoints for each concept.
- Add test suite with mocked LLM calls.
- Add LangSmith tracing (`LANGSMITH_TRACING=true`).
- Add hybrid retrieval (BM25 + vector) and reranking.
