"""Checks of the Python part (run by tests/test_project.m, or:  .venv\\Scripts\\python -m unittest discover -s tests)
  - s5 benchmark: DeLong, Nadeau-Bengio and Holm on known cases; no leakage in the
    nested CV (scaling inside the pipeline); folds read from MATLAB are stratified
  - s4 cross-check: the hand-written MATLAB Mann-Whitney test and AUC of stage s4
    agree with SciPy on the same per-cycle alpha (results/alpha_group_tests.csv)
Run run_project() first (reads results/)."""
import os
import sys
import unittest

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "stages"))
import s5_benchmark as B  # noqa: E402


class TestS5Statistics(unittest.TestCase):
    def test_delong(self):
        rng = np.random.default_rng(12)
        y = np.r_[np.zeros(60), np.ones(40)].astype(int)
        good, noise = y + 0.8 * rng.standard_normal(100), rng.standard_normal(100)
        a, se = B.delong(y, good)
        self.assertAlmostEqual(a, roc_auc_score(y, good), places=12)
        self.assertGreater(se, 0)
        self.assertEqual(B.delong(y, good, good), (0.0, 1.0))
        self.assertLess(B.delong(y, good, noise)[1], 0.01)

    def test_nadeau_bengio(self):
        u = np.random.default_rng(1).standard_normal(11)
        u = (u - u.mean()) / u.std(ddof=1)                   # sample variance exactly 1
        _, p = B.nadeau_bengio(2 * np.sqrt(1 / 11) + u, 0)   # t = 2, df = 10
        self.assertAlmostEqual(p, 0.073388, places=5)

    def test_holm(self):
        np.testing.assert_allclose(B.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertTrue(np.isnan(B.holm([0.01, np.nan])[1]))

    def test_scaling_inside_pipeline(self):
        for name, (_, family, est, _) in B.MODELS.items():
            if family == "supervised" and name not in ("tree", "rf", "gb", "nb"):
                self.assertIsInstance(est, Pipeline, name)   # scaler refitted on every training split


class TestS5Inputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(os.path.join(RES, "s5_input.csv"))

    def test_folds_stratified(self):
        d = self.df[self.df.group.isin(["H", "PS"])]
        for c in [c for c in d.columns if c.startswith("fold_r")]:
            share = d.groupby(c)["y"].mean()
            self.assertLess(share.max() - share.min(), 0.05, c)
        self.assertTrue((self.df.loc[self.df.group == "GL", "fold_r01"] == 0).all())

    def test_compare_table(self):
        T = pd.read_csv(os.path.join(RES, "classification_compare.csv"))
        self.assertEqual(int(T.is_reference.sum()), 1)
        self.assertTrue(T.AUC_cv.between(0, 1).all() and T.AUC_ho.between(0, 1).all())


class TestS4AgainstSciPy(unittest.TestCase):
    """Stage s4 (MATLAB, hand-written) vs scipy.stats on the same cycles."""

    def test_mann_whitney_and_auc(self):
        df = pd.read_csv(os.path.join(RES, "s5_input.csv"))
        mat = pd.read_csv(os.path.join(RES, "alpha_group_tests.csv"))
        n = 0
        for _, r in mat.iterrows():
            other = r["comparison"].split(" vs ")[1]
            d = df if r["scope"] == "all" else df[df.session == 2]
            a = d.loc[d.group == "H", "logAlpha_" + r["joint"]]
            b = d.loc[d.group == other, "logAlpha_" + r["joint"]]
            res = stats.mannwhitneyu(b, a, alternative="two-sided", method="asymptotic", use_continuity=True)
            self.assertAlmostEqual(res.statistic / (len(a) * len(b)), r["AUC"], places=10)
            np.testing.assert_allclose(res.pvalue, r["pMannWhitney"], rtol=1e-6, atol=1e-300)
            self.assertAlmostEqual(np.median(np.exp(a)), r["medianH"], places=10)
            n += 1
        self.assertGreater(n, 0)


if __name__ == "__main__":
    unittest.main()
