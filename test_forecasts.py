import unittest

import numpy as np
import pandas as pd

from ensemble import blend
from folds import train_kfold


class ForecastTests(unittest.TestCase):
    def test_alignment_and_formula(self):
        first = pd.DataFrame({"ID": ["b", "a"], "target": [10, 4]})
        second = pd.DataFrame({"ID": ["a", "b"], "target": [2, 20]})
        result = blend(first, second, first)
        self.assertEqual(list(result.ID), ["b", "a"])
        np.testing.assert_allclose(result.target, [15 * 0.93, 3 * 0.93])

    def test_malformed_submissions(self):
        valid = pd.DataFrame({"ID": ["b", "a"], "target": [10, 4]})
        for bad in (valid.iloc[:1], valid.assign(ID="a"), valid.assign(target=np.nan)):
            with self.assertRaises(ValueError):
                blend(valid, bad, valid)

    def test_repeated_folds(self):
        x = np.arange(60).reshape(30, 2)
        y = np.arange(30, dtype=float)
        config = dict(nrounds=5, early_stopping_rounds=2, nthread=1,
                      objective="reg:squarederror", eval_metric="rmse")
        models, oof, predicted, _, _ = train_kfold(config, x, y, x[:2], folds=3, repeats=2)
        self.assertEqual(len(models), 6)
        self.assertEqual(predicted.shape, (2,))
        self.assertEqual(oof.shape, (30,))
        self.assertTrue(np.isfinite(oof).all())
        self.assertIn("nrounds", config)


if __name__ == "__main__":
    unittest.main()
