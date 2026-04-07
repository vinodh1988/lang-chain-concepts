# Topic 03: Chains and LCEL

This folder contains a 10-step progression for learning LangChain chains from basic to advanced.

## Order

1. `03_00_chains_and_lcel.py`: Intro chain using prompt -> model -> parser
2. `03_01_simple_chain.py`: Smallest practical chain
3. `03_02_chain_with_preprocessing.py`: Add preprocessing with `RunnableLambda`
4. `03_03_chain_reuse.py`: Reuse model and parser across multiple chains
5. `03_04_batch_processing.py`: Run a chain across multiple inputs with `batch`
6. `03_05_parallel_generation.py`: Run multiple chains in parallel
7. `03_06_branching_by_difficulty.py`: Route inputs to different chain branches
8. `03_07_passthrough_assign.py`: Add derived fields into the chain input
9. `03_08_multi_step_composition.py`: Feed one chain output into another chain
10. `03_09_async_chain.py`: Use async execution with `ainvoke`

## Why Chains Matter

Chains are one of the central LangChain concepts because they let you build structured, reusable pipelines instead of scattering prompt logic across your code.
