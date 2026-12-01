# Student Scaffold

This `src/` folder is the student version of the lab.

- It keeps the same high-level structure
- The Python files are intentionally incomplete and contain pseudocode / TODOs
- The benchmark structure should include: standard benchmark + long-context stress benchmark
- Provided, no need to edit (not graded): `model_provider.py` (6 providers: `openai`, `custom`, `gemini`, `anthropic`, `ollama`, `openrouter`), `config.py`, `vi_text.py`
- Live mode (LangChain/LangGraph) is an optional bonus; offline mode is enough for the required part

Suggested flow:

1. Read `config.py` and `vi_text.py` (provided)
2. Implement `memory_store.py`
3. Finish `agent_baseline.py`
4. Finish `agent_advanced.py`
5. Implement `benchmark.py`
6. Make `test_agents.py` pass

Datasets are available at the repo root in `data/`.
