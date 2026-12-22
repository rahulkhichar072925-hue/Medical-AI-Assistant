import unittest
from unittest.mock import patch

import pandas as pd

import symptom_model


class SymptomPredictionTests(unittest.TestCase):
    def setUp(self):
        self.bundle = {
            "symptoms": ["fever", "rash", "chills"],
            "symptom_rates": pd.DataFrame(
                {
                    "fever": [0.9, 0.9],
                    "rash": [0.9, 0.0],
                    "chills": [0.9, 0.0],
                },
                index=["Dengue", "Common Cold"],
            ),
        }

    def test_partial_symptoms_rank_by_selected_symptom_patterns(self):
        with patch.object(symptom_model, "load", return_value=self.bundle):
            predictions, _ = symptom_model.predict(["fever", "rash"])

        self.assertEqual(predictions[0][0], "Dengue")
        self.assertAlmostEqual(predictions[0][1], 0.9)

    def test_unknown_symptoms_are_rejected(self):
        with patch.object(symptom_model, "load", return_value=self.bundle):
            with self.assertRaisesRegex(ValueError, "Unknown symptoms"):
                symptom_model.predict(["not_a_supported_symptom"])


if __name__ == "__main__":
    unittest.main()
