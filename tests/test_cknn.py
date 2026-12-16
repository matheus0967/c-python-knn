import math
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

# Build the C core once so the tests run from a fresh clone.
subprocess.run([sys.executable, str(ROOT / "build.py")], check=True,
               capture_output=True)

from cknn import KNNClassifier  # noqa: E402


class KNNClassifierTest(unittest.TestCase):
    def setUp(self):
        self.X = [[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]]
        self.y = [0, 0, 0, 1, 1, 1]

    def test_predicts_both_clusters(self):
        clf = KNNClassifier(k=3).fit(self.X, self.y)
        self.assertEqual(clf.predict([[0.2, 0.1], [10.4, 10.2]]), [0, 1])

    def test_perfect_score_on_training_data(self):
        clf = KNNClassifier(k=1).fit(self.X, self.y)
        self.assertEqual(clf.score(self.X, self.y), 1.0)

    def test_k_larger_than_samples_rejected(self):
        with self.assertRaises(ValueError):
            KNNClassifier(k=99).fit(self.X, self.y)

    def test_nan_and_inf_rejected(self):
        clf = KNNClassifier(k=1).fit(self.X, self.y)
        with self.assertRaises(ValueError):
            clf.predict_one([math.nan, 0])
        with self.assertRaises(ValueError):
            KNNClassifier(k=1).fit([[math.inf, 0]], [0])

    def test_wrong_feature_count_rejected(self):
        clf = KNNClassifier(k=1).fit(self.X, self.y)
        with self.assertRaises(ValueError):
            clf.predict_one([1, 2, 3])

    def test_predict_before_fit_rejected(self):
        with self.assertRaises(RuntimeError):
            KNNClassifier(k=1).predict_one([0, 0])


if __name__ == "__main__":
    unittest.main()
