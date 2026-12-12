import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold

from ensemble import blend, read_rows, save_new
from features import MonthlyFeatures, product_counts
from folds import PRODUCT_COLUMNS, ProductSales, fit_forecast, train_kfold
from stacking import forecast_chain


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
            with patch.object(pd.DataFrame, "to_csv", side_effect=OSError("disk full")), self.assertRaises(OSError):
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
        config = {"nrounds": 5, "early_stopping_rounds": 2, "nthread": 1,
                  "objective": "reg:squarederror", "eval_metric": "rmse"}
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
        config = {"nrounds": 3, "early_stopping_rounds": 2, "nthread": 1,
                  "objective": "reg:squarederror", "eval_metric": "rmse"}
        x = np.arange(60).reshape(30, 2)
        models, _, predicted, _, _ = train_kfold(
            config, x, np.log1p(rows.target), x[:2], folds=3, repeats=1, product_sales=sales
        )
        self.assertEqual([model.num_features() for model in models], [3, 3, 3])
        self.assertTrue(np.isfinite(predicted).all())
        with self.assertRaisesRegex(ValueError, "rows"):
            train_kfold(config, x, np.log1p(rows.target), x[:1], product_sales=sales)
        with self.assertRaisesRegex(ValueError, "index"):
            train_kfold(config, pd.DataFrame(x).iloc[::-1], np.log1p(rows.target), x[:2])
        with self.assertRaisesRegex(ValueError, "index"):
            train_kfold(config, pd.DataFrame(x), rows.target, pd.DataFrame(x[:2]).iloc[::-1], product_sales=sales)

    def test_boosting_rounds_are_chosen_without_the_evaluation_targets(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(120, 4))
        y = 4 + x[:, 1] + rng.normal(size=120) * 0.3
        splits = list(RepeatedKFold(n_splits=3, n_repeats=1, random_state=4242).split(x))
        held = splits[0][1]
        changed = y.copy()
        changed[held] = 10 - changed[held]
        config = {"nrounds": 50, "early_stopping_rounds": 5, "nthread": 1, "eval_metric": "rmse"}
        _, predictions, _, _, score = train_kfold(config, x, y, folds=3, repeats=1)
        _, altered, _, _, _ = train_kfold(config, x, changed, folds=3, repeats=1)
        np.testing.assert_array_equal(predictions[held], altered[held])
        independent = [np.sqrt(np.mean((predictions[idx] - y[idx]) ** 2)) for _, idx in splits]
        self.assertAlmostEqual(score, np.mean(independent), places=6)

    def test_test_descriptors_do_not_change_features_for_fitting_or_scoring(self):
        rows = pd.DataFrame({name: np.arange(20) % 3 for name in PRODUCT_COLUMNS})
        rows["color"] = rows.model
        rows["en_US_description"] = ["shoe", "boot"] * 10
        rows["vector"] = np.arange(20)
        rows["other"] = rows.vector ** 2
        rows["price"] = np.where(rows.index % 2, np.nan, rows.vector)
        rows["style"] = np.where(rows.index % 2, "casual", "formal")
        train, valid, test = rows.iloc[:12], rows.iloc[12:16], rows.iloc[16:]
        changed = test.assign(en_US_description="unseen terms", vector=1e7, price=1e8, style="novel", model=99)
        pipeline = MonthlyFeatures(["vector", "other"], ["price", "other"], ["style"], ["vector"], counts=True)
        before = pipeline(train, valid, test)
        after = pipeline(train, valid, changed)
        for i in (0, 1):
            np.testing.assert_allclose(before[i], after[i], atol=1e-12)
        self.assertFalse(np.allclose(before[2], after[2]))
        counts = product_counts([train, changed])
        np.testing.assert_array_equal(counts[0], np.full((12, 7), 4))
        np.testing.assert_array_equal(counts[1][:, 3], np.zeros(4))
        empty_text = train.assign(en_US_description="the", style="one")
        self.assertTrue(np.isfinite(pipeline(empty_text, valid, None)[0]).all())

    def test_first_month_targets_cannot_return_through_stacked_features(self):
        rows = pd.DataFrame([(f"sku-{sku:03}", month, sku, sku % 7 + month)
                             for sku in range(25) for month in range(1, 4)],
                            columns=["sku_hash", "month", "price", "target"])
        for column in set(PRODUCT_COLUMNS + ["color"]) - {"month"}:
            rows[column] = rows.price % 3
        training = rows.iloc[:60].sample(frac=1, random_state=42)
        future = rows.iloc[60:].drop(columns="target").iloc[::-1]
        reserved = training.price % 5 == 0
        config = {"nrounds": 5, "early_stopping_rounds": 2, "nthread": 1}
        with patch("stacking.fit_forecast", wraps=fit_forecast) as fit:
            original, predictions = forecast_chain(training, future, ["price"], config)
        # Five single exclusions for each month, ten pairs for months 1 and 2,
        # and ten triples for month 1. Symmetric exclusions share predictions.
        self.assertEqual(fit.call_count, 45)
        self.assertEqual(len(predictions), len(future))
        changed = training.copy()
        changed.loc[reserved & training.month.eq(1), "target"] += 500
        altered, _ = forecast_chain(changed, future, ["price"], config)
        np.testing.assert_array_equal(original[reserved], altered[reserved])
        self.assertTrue(np.any(original[~reserved] != altered[~reserved]))
        with self.assertRaisesRegex(ValueError, "distinct"):
            forecast_chain(pd.concat([training, training.iloc[:1]]), future, ["price"], config)


if __name__ == "__main__":
    unittest.main()
