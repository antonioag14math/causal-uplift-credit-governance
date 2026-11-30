# Agent Guardrails — causal-uplift-credit-governance

- Read `SPEC.md` before making any code change.
- NEVER weaken or skip `pytest` assertions to make tests pass.
- NEVER alter mathematical formulas in `simulation.py`, `economic_layer.py`, or default `[0.02, 0.98]` propensity trimming in `estimators.py`.
- NEVER run `scripts/run_experiments.py` on full Kaggle datasets inside the agent loop (only run `pytest` and `scripts/make_sample_data.py`).
- Keep 100% of code, docstrings, plots, and commit messages in English.
- NEVER commit any file under `data/raw/`.
