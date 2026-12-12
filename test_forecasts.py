import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from ensemble import blend, read_rows, save_new
from folds import PRODUCT_COLUMNS, ProductSales, train_kfold


class ForecastTests(unittest.TestCase):
    def test_alignment_and_formula(self):
        first = pd.DataFrame({"ID": ["b", "a"], "target": [10, 4]})
        second = pd.DataFrame({"ID": ["a", "b"], "target": [2, 20]})
        result = blend(first, second, first)
        self.assertEqual(list(result.ID), ["b", "a"])
        np.testing.assert_allclose(result.target, [15 * 0.93, 3 * 0.93])

    def test_malformed_submissions(self):
        valid = pd.DataFrame({"ID": ["b", "a"], "target": [10, 4]})
        for bad in (valid.iloc[:1], valid.assign(ID="a"), valid.assign(target=np.nan),
                    valid.assign(ID=["a", " "]), valid.drop(columns="ID"),
                    valid.drop(columns="target")):
            with self.assertRaises(ValueError):
                blend(valid, bad, valid)

    def test_literal_identifiers_and_exclusive_output(self):
        frame = pd.DataFrame({"ID": ["NA", "001", "1"], "target": [12, 4, 6]})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "forecast.csv.gz"
            save_new(frame, path)
            with self.assertRaises(FileExistsError):
                save_new(frame[::-1], path)
            pd.testing.assert_frame_equal(read_rows(path, frame.ID), frame)
            with self.assertRaisesRegex(ValueError, "expected IDs"):
                read_rows(path, ["NA", "001", "2"])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_failed_write_leaves_no_partial_submission(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "forecast.csv"
            with patch.object(pd.DataFrame, "to_csv", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    save_new(pd.DataFrame(), path)
            self.assertEqual(list(path.parent.iterdir()), [])

    def test_product_encoding_ignores_all_held_out_targets(self):
        rows = pd.DataFrame({name: [1] * 6 for name in PRODUCT_COLUMNS})
        rows["model"] = ["a", "a", "b", "a", "a", "unknown"]
        rows["target"] = [5, 11, 40, 1000, 9000, 700]
        rows["macro_material"] = np.nan
        test = rows.iloc[[5, 1, 2]].drop(columns="target")
        for withheld in ([1000, 9000, 700], [1000000, 0, 9]):
            rows.loc[3:, "target"] = withheld
            sales = ProductSales(rows, test)
            fit, valid, predict = sales.encode([0, 1, 2], [3, 4, 5])
            np.testing.assert_allclose(fit, [11, 5, np.nan])
            np.testing.assert_allclose(valid, [8, 8, np.nan])
            np.testing.assert_allclose(predict, [np.nan, 8, 40])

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
        lean = train_kfold(config, x, y, x[:2], folds=3, repeats=2, retain_models=False)
        self.assertEqual(lean[0], [])
        np.testing.assert_allclose(lean[1], oof)
        np.testing.assert_allclose(lean[2], predicted)

    def test_training_adds_one_fold_specific_feature(self):
        rows = pd.DataFrame({name: np.ones(30) for name in PRODUCT_COLUMNS})
        rows["target"] = np.arange(30)
        sales = ProductSales(rows, rows.iloc[:2])
        config = dict(nrounds=3, early_stopping_rounds=2, nthread=1,
                      objective="reg:squarederror", eval_metric="rmse")
        x = np.arange(60).reshape(30, 2)
        models, _, predicted, _, _ = train_kfold(
            config, x, np.log1p(rows.target), x[:2], folds=3, repeats=1, product_sales=sales
        )
        self.assertEqual([model.num_features() for model in models], [3, 3, 3])
        self.assertTrue(np.isfinite(predicted).all())
        with self.assertRaisesRegex(ValueError, "rows"):
            train_kfold(config, x, np.log1p(rows.target), x[:1], product_sales=sales)


if __name__ == "__main__":
    unittest.main()
