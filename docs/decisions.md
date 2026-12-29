# Decisions log

Append-only, newest first. Never rewrite an old entry; add a new one that replaces it.

## 2026-12-29 — Codebase cleanup and tech-debt removal

- **Status:** changed
- **Context:** First dedicated cleanup pass on `fraud_detection_prototype` (PR #1). Found a logic bug in `rules.is_suspicious_phone`, an edge-case issue in `rules.is_suspicious_email`, duplicated constants/heuristics across `model.py` and `rules.py`, import-time global RNG seeding, retraining on every Streamlit rerun, a 42-line `pip freeze` `requirements.txt`, tracked `__pycache__/` bytecode files, no `.gitignore`, no tests, and minimal documentation.
- **Options considered:**
  1. Leave `requirements.txt` as a full `pip freeze` lockfile vs. trim to the 4 direct runtime dependencies.
  2. Use `pytest` vs. stdlib `unittest` for the test suite.
  3. Keep global RNG seeding in `model.py` vs. pass an explicit `seed` to a local `random.Random(seed)`.
- **Decision:**
  - Trimmed `requirements.txt` to the 4 direct runtime dependencies (`numpy==2.3.1`, `pandas==2.3.0`, `scikit-learn==1.7.0`, `streamlit==1.46.1`) so Render/local installs stay clean and maintainable without locking unrelated transitive packages.
  - Used stdlib `unittest` so `tests/test_rules.py` runs in any Python 3 environment with zero extra packages, while `tests/test_model.py` cleanly skips if ML dependencies are absent.
  - Replaced import-time global RNG seeding with a local `random.Random(seed)` parameter so calling `generate_mock_data` is deterministic and side-effect free.
  - Cached model training with `@st.cache_resource` in `app.py` and shared `FEATURE_COLUMNS` / `AMOUNT_SCALE` via `build_feature_frame` to eliminate wasted retraining and scikit-learn feature-name warnings.
  - Removed tracked `__pycache__/` files and added `.gitignore`, `CLAUDE.md`, `GEMINI.md`, `CHANGELOG.md`, `docs/decisions.md`, and `docs/prompts/` to align with `agents-workflow` tracking rules.
- **Why:** Fixes real bugs, removes duplication and bloat, speeds up dashboard interactions, and keeps the repo cleanly runnable and test-verified.
- **Revisit when:** If reproducible lockfile pinning is needed in production, adopt `uv.lock` or `pip-compile`; if the app moves off mock data, add integration tests with a real dataset and switch `test_model.py` to run unconditionally in the project virtualenv.
