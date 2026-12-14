"""
Boruta-SHAP feature selection (2026-12-14).

BorutaShap (unmaintained since 2021) broke on current numpy, scipy and shap,
and every break was swallowed: training logged "Boruta-SHAP failed" and kept
all features. ml_signal._borutashap_class() makes it run again.

Run on the VPS:
    cd /var/www/crypto_bot && venv/bin/python -m unittest tests.test_feature_selection -v
"""
import importlib.util
import unittest

import numpy as np
import pandas as pd

import ml_signal

HAS_DEPS = all(importlib.util.find_spec(m) for m in ("BorutaShap", "shap", "xgboost"))


class ShapShapes(unittest.TestCase):
    """Every layout shap has used gives the same per-feature importance."""

    def setUp(self):
        rng = np.random.default_rng(1)
        self.per_class = [rng.normal(size=(40, 5)) for _ in range(3)]   # 3 classes, 5 features
        self.expected = sum(np.abs(v).mean(0) for v in self.per_class)

    def check(self, values):
        np.testing.assert_allclose(ml_signal._mean_abs_shap(values, 5), self.expected)

    def test_list_per_class(self):                    # shap < 0.45
        self.check(self.per_class)

    def test_samples_features_classes(self):          # shap >= 0.45
        self.check(np.stack(self.per_class, axis=2))

    def test_classes_samples_features(self):
        self.check(np.stack(self.per_class, axis=0))

    def test_single_output(self):
        np.testing.assert_allclose(ml_signal._mean_abs_shap(self.per_class[0], 5),
                                   np.abs(self.per_class[0]).mean(0))


@unittest.skipUnless(HAS_DEPS, "BorutaShap / shap / xgboost not installed")
class SelectionRuns(unittest.TestCase):
    def test_it_keeps_the_informative_features_and_drops_noise(self):
        import xgboost as xgb
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(600, 10)), columns=[f"f{i}" for i in range(10)])
        y = pd.Series(np.digitize(X["f0"] + 0.8 * X["f1"] + rng.normal(scale=0.5, size=600),
                                  [-0.7, 0.7]))           # 3 classes, like the model's labels
        selector = ml_signal._borutashap_class()(
            model=xgb.XGBClassifier(n_estimators=40, max_depth=3, verbosity=0,
                                    eval_metric="mlogloss", n_jobs=2),
            importance_measure="shap", classification=True)
        selector.fit(X=X, y=y, n_trials=15, verbose=False)
        self.assertEqual(sorted(selector.Subset().columns), ["f0", "f1"])


if __name__ == "__main__":
    unittest.main()
