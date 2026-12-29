"""Unit tests for mock data generation and model training in model.py."""

import unittest
import warnings

try:
    import numpy  # noqa: F401
    import pandas as pd
    import sklearn  # noqa: F401

    HAS_ML_DEPS = True
except ModuleNotFoundError:
    HAS_ML_DEPS = False


@unittest.skipUnless(HAS_ML_DEPS, "pandas/numpy/scikit-learn not installed")
class TestModel(unittest.TestCase):
    def test_generate_mock_data_is_deterministic_for_same_seed(self):
        from model import generate_mock_data

        df1 = generate_mock_data(n=50, seed=123)
        df2 = generate_mock_data(n=50, seed=123)
        pd.testing.assert_frame_equal(df1, df2)

    def test_generate_mock_data_has_expected_columns_and_size(self):
        from model import FEATURE_COLUMNS, generate_mock_data

        df = generate_mock_data(n=30, seed=7)
        self.assertEqual(len(df), 30)
        for col in [*FEATURE_COLUMNS, "fraud_label", "order_id", "ip_address"]:
            self.assertIn(col, df.columns)

    def test_train_model_and_predict_without_feature_name_warning(self):
        from model import build_feature_frame, generate_mock_data, train_model

        training_data = generate_mock_data(n=200, seed=42)
        model = train_model(training_data)
        sample = build_feature_frame(
            {
                "mismatch": False,
                "suspicious_email": True,
                "suspicious_phone": False,
                "repeated_ip": False,
            },
            amount=1500,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prob = model.predict_proba(sample)[0][1]
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        self.assertFalse(
            any("feature names" in str(w.message) for w in caught),
            f"Unexpected feature-names warning: {[str(w.message) for w in caught]}",
        )


if __name__ == "__main__":
    unittest.main()
