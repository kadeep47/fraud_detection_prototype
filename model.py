"""Mock order generation and logistic regression training for COD fraud detection."""

import random

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from rules import DISPOSABLE_DOMAINS, is_suspicious_phone

# Single source of truth for feature column ordering and amount scaling.
FEATURE_COLUMNS = [
    "mismatch",
    "suspicious_email",
    "suspicious_phone",
    "repeated_ip",
    "amount",
]
AMOUNT_SCALE = 1000.0
DEFAULT_SEED = 42

_DISPOSABLE_DOMAIN_LIST = tuple(sorted(DISPOSABLE_DOMAINS))
_NORMAL_DOMAINS = ("gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "example.com")
_RULE_WEIGHTS = {
    "mismatch": 1.0,
    "suspicious_email": 1.2,
    "suspicious_phone": 0.8,
    "repeated_ip": 1.0,
    "amount": 0.0005,  # weight per currency unit (0.5 per 1000 amount)
}
_INTERCEPT = -2.4  # bias term for roughly 20-30% base fraud rate


def generate_mock_data(n: int = 500, seed: int | None = DEFAULT_SEED) -> pd.DataFrame:
    """Generate a mock dataset of n e-commerce orders with features and fraud_label.

    Uses a local Random instance so calling this function never mutates global RNG state.
    """
    rng = random.Random(seed)

    def random_ip() -> str:
        return (
            f"{rng.randint(1, 255)}.{rng.randint(0, 255)}"
            f".{rng.randint(0, 255)}.{rng.randint(1, 255)}"
        )

    ip_list = [random_ip() for _ in range(n)]
    # Deliberately repeat up to 3 IPs across up to 3 orders to exercise repeated_ip.
    repeat_ips = rng.sample(ip_list, min(3, n))
    for ip in repeat_ips:
        for idx in rng.sample(range(n), min(3, n)):
            ip_list[idx] = ip

    data = []
    for i in range(n):
        pin_code = rng.randint(100000, 999999)
        ship_pin = pin_code if rng.random() < 0.8 else rng.randint(100000, 999999)
        mismatch = int(ship_pin != pin_code)

        billing_address = f"{i} Green Street, CityX, {pin_code}"
        shipping_address = (
            billing_address
            if mismatch == 0
            else f"{i} High Street, CityY, {ship_pin}"
        )

        domain = (
            rng.choice(_DISPOSABLE_DOMAIN_LIST)
            if rng.random() < 0.1
            else rng.choice(_NORMAL_DOMAINS)
        )
        email_user = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=5))
        email = f"{email_user}@{domain}"
        suspicious_email = int(domain in DISPOSABLE_DOMAINS)

        phone = "".join(str(rng.randint(0, 9)) for _ in range(10))
        suspicious_phone = int(rng.random() < 0.1 or is_suspicious_phone(phone))

        amount = rng.randint(100, 5000)

        data.append(
            {
                "order_id": i + 1,
                "billing_address": billing_address,
                "shipping_address": shipping_address,
                "billing_pin": pin_code,
                "shipping_pin": ship_pin,
                "email": email,
                "phone": phone,
                "ip_address": ip_list[i],
                "mismatch": mismatch,
                "suspicious_email": suspicious_email,
                "suspicious_phone": suspicious_phone,
                "amount": amount,
            }
        )

    df = pd.DataFrame(data)
    df["repeated_ip"] = df["ip_address"].duplicated(keep=False).astype(int)

    linear_score = (
        df["mismatch"] * _RULE_WEIGHTS["mismatch"]
        + df["suspicious_email"] * _RULE_WEIGHTS["suspicious_email"]
        + df["suspicious_phone"] * _RULE_WEIGHTS["suspicious_phone"]
        + df["repeated_ip"] * _RULE_WEIGHTS["repeated_ip"]
        + df["amount"] * _RULE_WEIGHTS["amount"]
        + _INTERCEPT
    )
    fraud_prob = 1 / (1 + np.exp(-linear_score))
    df["fraud_label"] = (fraud_prob > 0.5).astype(int)
    return df


def build_feature_frame(flags: dict, amount: float) -> pd.DataFrame:
    """Build a single-row feature DataFrame aligned with FEATURE_COLUMNS for inference."""
    return pd.DataFrame(
        [
            {
                "mismatch": int(flags["mismatch"]),
                "suspicious_email": int(flags["suspicious_email"]),
                "suspicious_phone": int(flags["suspicious_phone"]),
                "repeated_ip": int(flags["repeated_ip"]),
                "amount": amount / AMOUNT_SCALE,
            }
        ],
        columns=FEATURE_COLUMNS,
    )


def train_model(training_data: pd.DataFrame) -> LogisticRegression:
    """Train and return a logistic regression model on the given training dataset."""
    X = training_data[FEATURE_COLUMNS].copy()
    X["amount"] = X["amount"] / AMOUNT_SCALE
    y = training_data["fraud_label"]
    model = LogisticRegression(solver="lbfgs")
    model.fit(X, y)
    return model
