# fraud_detection_prototype: guide for AI agents

Shared rules: [kadeep47/agents-workflow](https://github.com/kadeep47/agents-workflow) `AGENTS.md`. This file adds what is specific to this repo and wins on conflicts.

## Commands

- Run app: `streamlit run app.py`
- Run tests: `python3 -m unittest discover -s tests -v`
- Syntax check: `python3 -m py_compile app.py model.py rules.py tests/test_rules.py tests/test_model.py`

## Structure

- `app.py` — Streamlit UI and order-ingestion loop.
- `model.py` — Mock data generator, shared feature schema (`FEATURE_COLUMNS`, `AMOUNT_SCALE`), and `LogisticRegression` training.
- `rules.py` — Pure rule-based fraud checks and `DISPOSABLE_DOMAINS`.
- `tests/` — `unittest` suite (`test_rules.py`, `test_model.py`).

## TODO

`TODO.md` tracks this repo's feature and implementation work. Check it before starting work, and keep it current: every entry says why it is needed, when it is needed, and its timeline.
