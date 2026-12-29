# Changelog

All notable changes to this project are documented here. Format follows date headings, newest first.

## 2026-12-29

### Added
- `.gitignore` covering Python bytecode caches, virtualenvs, `.env` files, test caches, and `.DS_Store`.
- `tests/test_rules.py` and `tests/test_model.py` using stdlib `unittest`.
- `model.build_feature_frame`, `FEATURE_COLUMNS`, `AMOUNT_SCALE`, and `DEFAULT_SEED` for single-source-of-truth inference alignment.
- Project memory and agent files: `CLAUDE.md`, `GEMINI.md`, `CHANGELOG.md`, `docs/decisions.md`, and `docs/prompts/`.

### Changed
- `app.py`: cached model training with `@st.cache_resource` so button clicks no longer retrain `LogisticRegression` on every Streamlit rerun; used `build_feature_frame` to match training column names; used `DEFAULT_SEED + 1` for simulated incoming orders.
- `model.py`: replaced global `random.seed(42)` / `np.random.seed(42)` import side effects with an explicit `seed` parameter using a local `random.Random(seed)`; reused `DISPOSABLE_DOMAINS` and `is_suspicious_phone` from `rules.py`; simplified `repeated_ip` calculation to `duplicated(keep=False)`.
- `requirements.txt`: trimmed from a 42-package `pip freeze` dump to the 4 direct runtime dependencies (`numpy`, `pandas`, `scikit-learn`, `streamlit`) with original pinned versions preserved.
- `README.md` and `AGENTS.md`: rewritten cleanly with architecture, setup, run, and test commands; moved stray Truecaller API comment from `rules.py` to `README.md` future ideas.

### Fixed
- `rules.is_suspicious_phone`: fixed impossible length check (`len(phone) < 9 and len(phone) > 11` → `or`), which previously failed to flag short, long, or empty phone numbers and crashed with `IndexError` on `""`.
- `rules.is_suspicious_email`: trimmed whitespace and switched to `rsplit("@", 1)` so addresses with surrounding spaces or multiple `@` symbols inspect the final domain.

### Removed
- Tracked Python bytecode files `__pycache__/model.cpython-313.pyc` and `__pycache__/rules.cpython-313.pyc` from git history going forward.
- Stray comment `# truecaller api to track and know the name and spam marking` at the bottom of `rules.py` (noted under Future Ideas in `README.md`).
