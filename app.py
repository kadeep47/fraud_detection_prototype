"""Streamlit dashboard for real-time COD fraud detection monitoring."""

import pandas as pd
import streamlit as st

from model import (
    DEFAULT_SEED,
    build_feature_frame,
    generate_mock_data,
    train_model,
)
from rules import apply_rules

INTERNAL_COLUMNS = [
    "fraud_label",
    "mismatch",
    "suspicious_email",
    "suspicious_phone",
    "repeated_ip",
]
RISK_THRESHOLD_PERCENT = 50.0


@st.cache_resource
def load_trained_model():
    """Generate mock historical data and train the model once per server session."""
    training_data = generate_mock_data(n=500, seed=DEFAULT_SEED)
    return train_model(training_data)


st.title("Parania Inc. - Fraud Detection Dashboard")
st.write("## Real-time Order Monitoring for COD Fraud Prevention")

with st.spinner("Training fraud detection model on historical data..."):
    model = load_trained_model()
st.success("Model trained. Ready to process new orders.")

if "new_orders" not in st.session_state:
    # Use a distinct seed from training data to simulate unseen incoming orders.
    new_orders_df = generate_mock_data(n=20, seed=DEFAULT_SEED + 1)
    new_orders_df = new_orders_df.drop(columns=INTERNAL_COLUMNS)
    st.session_state.new_orders = new_orders_df.to_dict(orient="records")
    st.session_state.processed_orders = []
    st.session_state.seen_ips = set()

if st.button("Ingest Next Order"):
    if st.session_state.new_orders:
        next_order = st.session_state.new_orders.pop(0)
        flags = apply_rules(next_order, st.session_state.seen_ips)
        features = build_feature_frame(flags, next_order["amount"])

        risk_prob = model.predict_proba(features)[0][1]
        risk_percent = round(risk_prob * 100, 2)
        flagged = risk_percent >= RISK_THRESHOLD_PERCENT or any(flags.values())

        triggered_rules = [
            name.replace("_", " ").title() for name, val in flags.items() if val
        ]
        st.session_state.processed_orders.append(
            {
                "Order ID": next_order["order_id"],
                "Email": next_order["email"],
                "Phone": next_order["phone"],
                "Billing Address": next_order["billing_address"],
                "Shipping Address": next_order["shipping_address"],
                "Amount": next_order["amount"],
                "Risk Score (%)": risk_percent,
                "Flagged": "Yes" if flagged else "No",
                "Alerts": ", ".join(triggered_rules),
            }
        )
        st.session_state.seen_ips.add(next_order["ip_address"])
    else:
        st.warning("No more new orders to ingest.")

if st.session_state.processed_orders:
    st.write("### Recent Orders")
    st.dataframe(pd.DataFrame(st.session_state.processed_orders))
else:
    st.info("Click **Ingest Next Order** to simulate an incoming order.")
