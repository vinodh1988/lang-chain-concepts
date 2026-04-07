# Topic 04: Memory and Chat History

This topic now covers memory from basic to advanced patterns.

## Suggested Order

1. `04_00_memory_with_history_wrapper.py`
   Baseline memory using `RunnableWithMessageHistory`.
2. `04_01_session_isolation.py`
   Separate memory state for different users/sessions.
3. `04_02_windowed_history.py`
   Keep only recent messages (windowed memory).
4. `04_03_manual_history_injection.py`
   Pass explicit history directly to the prompt.
5. `04_04_summarized_memory.py`
   Summarize old messages and keep compact context.
6. `04_05_file_backed_memory.py`
   Persist memory to disk between runs.
7. `04_06_entity_memory_profile.py`
   Store extracted user entities/profile fields.
8. `04_07_async_memory_chat.py`
   Async memory handling across concurrent sessions.

## What You Learn

- Session-scoped memory
- Memory windowing and pruning
- Summary memory for long chats
- Persistence strategy
- Entity/profile memory
- Async memory interactions
