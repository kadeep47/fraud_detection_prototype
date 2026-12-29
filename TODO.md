# TODO

## Basic information

This file tracks what this project still needs: features to build and
implementation work to do. Every entry, in either section, must say:

- **Why** — why this is needed at all.
- **When** — when it is needed (the trigger, milestone or date that makes it due).
- **Timeline** — the expected timeline to do it once it is due.

Add new entries under the right section, keep the checkboxes honest, and move
finished entries to the bottom with the date they were done. Record the work in
the commits and in `CHANGELOG.md` where this repo has one.

## Features

Feature work: new capabilities this project should gain. One entry per feature.

<!--
### <Feature name>

- [ ] <What to build, in one or two lines.>
  - **Why:** <why this feature is needed>
  - **When:** <when it is needed — trigger, milestone or date>
  - **Timeline:** <expected timeline once due>
-->

_No feature entries yet._

## Implementation

Implementation work: building, fixing, cleaning up and improving what exists.
One entry per piece of work, each with why, when and timeline as above.

_No open implementation entries._

## Completed

- [x] **Codebase cleanup, tech-debt removal and optimisation** (done **2026-12-29**) —
  cleaned up the codebase end to end:
  - Fixed `is_suspicious_phone` impossible length check (`and` → `or`), empty-string `IndexError`, and whitespace handling in `rules.py`.
  - Fixed `is_suspicious_email` to trim whitespace and use `rsplit("@", 1)` for multi-`@` inputs.
  - Removed duplicated `disposable_domains` and phone heuristics in `model.py` by reusing `DISPOSABLE_DOMAINS` and `is_suspicious_phone` from `rules.py`.
  - Replaced import-time global RNG seeding in `model.py` with an explicit local `random.Random(seed)` parameter, simplified `repeated_ip` calculation with `.duplicated(keep=False)`, and exported `FEATURE_COLUMNS`, `AMOUNT_SCALE`, and `build_feature_frame`.
  - Cached model training in `app.py` with `@st.cache_resource` to avoid retraining on every Streamlit rerun, passed a `DataFrame` via `build_feature_frame` to eliminate scikit-learn feature-name warnings, and seeded simulated incoming orders with `DEFAULT_SEED + 1`.
  - Added `.gitignore`, removed tracked `__pycache__/` `.pyc` files, and trimmed `requirements.txt` from a 42-line `pip freeze` dump to the 4 direct runtime packages (`numpy`, `pandas`, `scikit-learn`, `streamlit`).
  - Added `tests/test_rules.py` and `tests/test_model.py` (`unittest`).
  - Updated `README.md` and `AGENTS.md`, and added `CLAUDE.md`, `GEMINI.md`, `CHANGELOG.md`, `docs/decisions.md`, and `docs/prompts/`.
  - **Verified:** `py_compile` passed on all 5 Python files; `python3 -m unittest discover -s tests -v` ran 18 tests — 15 passed (`test_rules.py`), 3 skipped (`test_model.py`, because `pandas`/`numpy`/`scikit-learn` are not installed in this environment).
  - **Why:** every idea here has gone through multiple iterations and changes
    without a dedicated cleanup pass, so debt and misalignment accumulate.
  - **When:** before the next feature iteration on this repo, or whenever an
    agent next picks this repo up — whichever comes first.
  - **Timeline:** one focused pass; small repos in a single sitting, larger
    ones split into reviewed commits on the same branch.
