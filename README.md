# Fraud Detection Prototype

A Streamlit prototype for monitoring Cash-on-Delivery (COD) e-commerce orders using rule-based checks combined with a logistic regression classifier.

> **Assumption:** Non-account-based ordering system where phone numbers and email addresses are supplied per order (without account verification).

## Architecture

- **`app.py`** — Streamlit dashboard that trains the model once per server session (`@st.cache_resource`), simulates 20 incoming orders with a distinct random seed, runs rule checks and model inference on button press, and displays processed orders and triggered alerts.
- **`model.py`** — Generates deterministic mock historical orders (`generate_mock_data`), defines the shared `FEATURE_COLUMNS` / `AMOUNT_SCALE` contract, builds inference feature frames (`build_feature_frame`), and trains the `LogisticRegression` model (`train_model`).
- **`rules.py`** — Defines rule-based fraud checks (`is_address_mismatch`, `is_suspicious_email`, `is_suspicious_phone`), shared `DISPOSABLE_DOMAINS`, and the non-mutating `apply_rules` helper.
- **`tests/`** — Standard-library `unittest` suite covering rule logic (`tests/test_rules.py`) and model/data helpers (`tests/test_model.py`, skipped automatically when ML dependencies are not installed).

## Setup & Local Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

Syntax check without ML dependencies:

```bash
python3 -m py_compile app.py model.py rules.py tests/test_rules.py tests/test_model.py
```

## Environment Variables

No environment variables or API keys are required for this prototype.

## Deployment

- Live prototype URL: https://parania-fraud-detection-dashboard.onrender.com/ ⚠️ (recorded from original README; not verified in the 2026-12-29 cleanup session).

## Future Ideas

- Integrate a phone reputation / spam lookup API (e.g., Truecaller API) to enrich `is_suspicious_phone`.
- Replace synthetic mock data with persisted historical orders.
