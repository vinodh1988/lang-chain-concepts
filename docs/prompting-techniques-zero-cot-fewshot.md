# Zero-Shot vs Chain-of-Thought vs Few-Shot Prompting

This guide explains the differences and when to use each prompting style.

## Quick Difference

| Technique | What it means | Prompt contains examples? | Typical use |
|---|---|---|---|
| Zero-shot | Ask directly with instructions only | No | Fast baseline, simple tasks |
| Chain-of-thought | Ask model to reason through steps | No (usually) | Multi-step logic/math/planning |
| Few-shot | Provide a few input-output examples first | Yes | Format-sensitive or style-consistent outputs |

## 1) Zero-Shot Prompting

### Definition
Zero-shot prompting gives the model a task without demonstrations. You rely on the model's general capabilities plus clear instructions.

### Example Prompt
"Classify this ticket as billing, technical, or account: `I was charged twice this month.`"

### Why use it
- Minimal prompt length
- Quick to iterate
- Good first baseline

### Limits
- May be less consistent for strict formatting
- Can fail on edge-case reasoning tasks

## 2) Chain-of-Thought Prompting

### Definition
Chain-of-thought prompting asks the model to solve the task step-by-step. It is useful when intermediate reasoning improves final correctness.

### Example Prompt
"Solve this logic puzzle step by step, then give the final answer: ..."

### Why use it
- Better on multi-step reasoning
- Helps decomposition of complex tasks

### Limits
- Longer outputs and latency
- For sensitive production cases, avoid exposing internal reasoning to end users and prefer concise rationale or hidden reasoning patterns

## 3) Few-Shot Prompting

### Definition
Few-shot prompting provides a small set of demonstrations before the new input. The model imitates the demonstrated mapping and style.

### Example Prompt
"Example 1: Input -> Output\nExample 2: Input -> Output\nNow do this new input..."

### Why use it
- Strong format control
- Better consistency for extraction, rewriting, and classification formats

### Limits
- More tokens per request
- Requires quality example curation

## Rule of Thumb

1. Start with zero-shot.
2. If reasoning quality is weak, add chain-of-thought style instructions.
3. If format/style consistency is weak, add few-shot demonstrations.

## LangChain Examples in This Repo

- Zero-shot: [src/topic_00_01_prompting_techniques/00_01_zero_shot_prompting.py](src/topic_00_01_prompting_techniques/00_01_zero_shot_prompting.py)
- Chain-of-thought style: [src/topic_00_01_prompting_techniques/00_02_chain_of_thought_prompting.py](src/topic_00_01_prompting_techniques/00_02_chain_of_thought_prompting.py)
- Few-shot: [src/topic_00_01_prompting_techniques/00_03_few_shot_prompting.py](src/topic_00_01_prompting_techniques/00_03_few_shot_prompting.py)
