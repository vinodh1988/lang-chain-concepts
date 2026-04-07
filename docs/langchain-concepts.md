# LangChain Concepts (Complete Learning Map)

This guide maps the most important LangChain concepts to scripts in this project.

## 0_01) Prompting Techniques (Zero-shot, CoT, Few-shot)
- What: Core prompting strategies to control output quality and consistency.
- In LangChain: template prompts and message composition.
- Scripts:
	- `src/topic_00_01_prompting_techniques/00_01_zero_shot_prompting.py`
	- `src/topic_00_01_prompting_techniques/00_02_chain_of_thought_prompting.py`
	- `src/topic_00_01_prompting_techniques/00_03_few_shot_prompting.py`
- Comparison doc:
	- `docs/prompting-techniques-zero-cot-fewshot.md`

## 1) Models (LLMs and Chat Models)
- What: A model is the engine that generates text.
- In LangChain: you usually use chat models (`ChatOpenAI`, `ChatGoogleGenerativeAI`).
- Script: `src/topic_01_prompts_and_models/01_00_prompts_and_models.py`
- Extra basics:
	- `src/topic_01_prompts_and_models/01_01_prompt_template_basics.py`
	- `src/topic_01_prompts_and_models/01_02_messages_prompt_roles.py`
	- `src/topic_01_prompts_and_models/01_03_provider_switching.py`

## 2) Prompts
- What: Structured input templates for reliable model behavior.
- In LangChain: `ChatPromptTemplate`, `MessagesPlaceholder`.
- Script: `src/topic_01_prompts_and_models/01_00_prompts_and_models.py`
- Extra basics:
	- `src/topic_01_prompts_and_models/01_01_prompt_template_basics.py`
	- `src/topic_01_prompts_and_models/01_02_messages_prompt_roles.py`

## 3) Output Parsing and Structured Output
- What: Force LLM output into JSON/Pydantic schema.
- In LangChain: `PydanticOutputParser`, `with_structured_output`.
- Script: `src/topic_02_structured_output/02_00_output_parsers_and_structured.py`
- Extra basics:
	- `src/topic_02_structured_output/02_01_pydantic_schema_basics.py`
	- `src/topic_02_structured_output/02_02_multiple_fields_extractor.py`
	- `src/topic_02_structured_output/02_03_validation_with_schema.py`
	- `src/topic_02_structured_output/02_04_optional_fields_and_defaults.py`
	- `src/topic_02_structured_output/02_05_nested_schema_and_lists.py`
	- `src/topic_02_structured_output/02_06_post_validation_loop.py`

## 4) Chains and LCEL
- What: Compose steps (prompt -> model -> parser).
- In LangChain: LCEL pipe syntax using `|` and `RunnableLambda`.
- Script: `src/topic_03_chains_and_lcel/03_00_chains_and_lcel.py`
- Extra basics:
	- `src/topic_03_chains_and_lcel/03_01_simple_chain.py`
	- `src/topic_03_chains_and_lcel/03_02_chain_with_preprocessing.py`
	- `src/topic_03_chains_and_lcel/03_03_chain_reuse.py`
	- `src/topic_03_chains_and_lcel/03_04_batch_processing.py`
	- `src/topic_03_chains_and_lcel/03_05_parallel_generation.py`
	- `src/topic_03_chains_and_lcel/03_06_branching_by_difficulty.py`
	- `src/topic_03_chains_and_lcel/03_07_passthrough_assign.py`
	- `src/topic_03_chains_and_lcel/03_08_multi_step_composition.py`
	- `src/topic_03_chains_and_lcel/03_09_async_chain.py`

## 5) Memory / Chat History
- What: Keep conversation context across turns.
- In LangChain: `RunnableWithMessageHistory` and history stores.
- Script: `src/topic_04_memory_and_chat_history/04_memory_and_chat_history.py`
- Extra basics:
	- `src/topic_04_memory_and_chat_history/04_00_memory_with_history_wrapper.py`
	- `src/topic_04_memory_and_chat_history/04_01_session_isolation.py`
	- `src/topic_04_memory_and_chat_history/04_02_windowed_history.py`
	- `src/topic_04_memory_and_chat_history/04_03_manual_history_injection.py`
	- `src/topic_04_memory_and_chat_history/04_04_summarized_memory.py`
	- `src/topic_04_memory_and_chat_history/04_05_file_backed_memory.py`
	- `src/topic_04_memory_and_chat_history/04_06_entity_memory_profile.py`
	- `src/topic_04_memory_and_chat_history/04_07_async_memory_chat.py`

## 6) Retrieval-Augmented Generation (RAG)
- What: Inject relevant external knowledge before answering.
- In LangChain: loaders, splitters, embeddings, vector stores, retrievers.
- Script: `src/topic_05_rag_basics/05_rag_basics.py`
- Advanced patterns:
	- `src/topic_05_rag_basics/05_01_query_rewriting.py`
	- `src/topic_05_rag_basics/05_02_multi_query_retrieval.py`
	- `src/topic_05_rag_basics/05_03_metadata_filtered_rag.py`
	- `src/topic_05_rag_basics/05_04_answer_with_citations.py`
	- `src/topic_05_rag_basics/05_05_retrieval_grading.py`
	- `src/topic_05_rag_basics/05_06_conversational_rag.py`
- Concept note:
	- `docs/advanced-rag-patterns.md`

## 7) Tools
- What: Functions the model can call (calculator, API wrappers, DB access).
- In LangChain: `@tool` decorator and tool schema inference.
- Script: `src/topic_06_tools_and_agents/06_tools_and_agents.py`

## 8) Agents
- What: Model chooses which tools to call and in which order.
- In LangChain: `create_tool_calling_agent` + `AgentExecutor`.
- Script: `src/topic_06_tools_and_agents/06_tools_and_agents.py`

## 9) Routing / Multi-Model Strategy
- What: Route tasks to different models by complexity/cost/speed.
- In LangChain: lightweight router chain + conditional model call.
- Script: `src/topic_07_router_multi_model/07_router_multi_model.py`

## 10) Graph Workflows (LangGraph)
- What: Explicit stateful workflows with branches and loops.
- In LangGraph: `StateGraph`, nodes, edges, compile/invoke.
- Script: `src/topic_08_langgraph_intro/08_langgraph_intro.py`

## 11) Callbacks and Observability
- What: Inspect token usage, timing, and intermediate calls.
- In LangChain: callback handlers and LangSmith tracing.
- Script: `src/topic_09_callbacks_observability/09_callbacks_observability.py`

## 12) Environment and Key Management
- What: Keep secrets out of code.
- In this project: `.env` + `.env.example` + `python-dotenv`.
- Script: `src/topic_00_environment/00_env_check.py`

## Extra Concepts You Should Know
- Document loaders and text splitters
- Embeddings and vector stores (Chroma, FAISS)
- Retrievers (`k`, filters, MMR)
- Guardrails and validation loops
- Streaming responses
- Async runnables
- Evaluation (exact match, semantic, LLM-as-judge)

These extras are referenced in README for next steps.
