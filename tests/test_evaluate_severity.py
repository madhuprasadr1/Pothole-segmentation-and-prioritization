import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_severity import compute_metrics, spearman_rank_corr


class ComputeMetricsTests(unittest.TestCase):
    def test_computes_confusion_counts_and_per_class_metrics(self):
        metrics, matrix = compute_metrics(
            ["low", "medium", "high", "high"],
            ["low", "high", "high", "medium"],
        )

        self.assertEqual(matrix.tolist(), [[1, 0, 0], [0, 0, 1], [0, 1, 1]])
        self.assertEqual(metrics["samples"], 4)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["within_one_accuracy"], 1.0)
        self.assertEqual(metrics["high_as_low_rate"], 0.0)
        self.assertEqual(metrics["classes"]["medium"]["recall"], 0.0)
        self.assertEqual(metrics["classes"]["high"]["support"], 2)

    def test_tracks_critical_high_as_low_misses(self):
        metrics, _ = compute_metrics(["high", "high", "low"], ["low", "high", "high"])
        self.assertEqual(metrics["high_as_low_rate"], 0.5)
        self.assertAlmostEqual(metrics["within_one_accuracy"], 1 / 3, places=3)

    def test_rejects_mismatched_labels(self):
        with self.assertRaises(ValueError):
            compute_metrics(["low"], [])

    def test_rejects_unknown_labels(self):
        with self.assertRaises(ValueError):
            compute_metrics(["unknown"], ["low"])

    def test_spearman_rank_corr(self):
        self.assertAlmostEqual(spearman_rank_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman_rank_corr([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
        self.assertEqual(spearman_rank_corr([1, 1, 1], [10, 20, 30]), 0.0)
        with self.assertRaises(ValueError):
            spearman_rank_corr([1, 2], [1])


if __name__ == "__main__":
    unittest.main()
