import unittest

import pandas as pd

from feature_engineering import add_features
from train_model import train


class RegressionTests(unittest.TestCase):
    def test_feature_values(self):
        rows = pd.DataFrame({"age": [20, 30], "bmi": [25, 28], "smoker": [0, 1]})
        features = add_features(rows)
        self.assertEqual(features.age_squared.tolist(), [400, 900])
        self.assertEqual(features.bmi_smoker.tolist(), [0, 28])
        self.assertNotIn("age_squared", rows)

    def test_notebook_results(self):
        model, stats = train()
        self.assertEqual((stats["n"], stats["test_n"]), (1337, 268))
        self.assertAlmostEqual(stats["mae"], 3068.33, places=2)
        self.assertAlmostEqual(stats["rmse"], 4810.78, places=2)
        self.assertAlmostEqual(stats["r2"], 0.87405, places=5)
        example = pd.DataFrame({
            "age": [35, 35], "sex": ["female"] * 2, "bmi": [26.5] * 2,
            "children": [1, 1], "smoker": [0, 1], "region": ["northeast"] * 2,
        })
        self.assertEqual(model.predict(example).round().tolist(), [6460, 27350])

