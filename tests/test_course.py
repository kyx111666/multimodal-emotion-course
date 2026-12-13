"""No files, labels or predictions from a real study are required."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from emotion.data import K, Stream, load, parse, repartition, synthetic
from emotion.experiment import late, run_grouped, run_main
from emotion.linear import GRID, assignments, choose, nested, transform
from emotion.metrics import calibration, changes, cluster_interval, scores
from emotion.neural import SMOKE, Additive, Fusion, standardize


def setUpModule():
    torch.set_num_threads(1)


class InputTests(unittest.TestCase):
    def test_invalid_rows(self):
        for key, value in (("id", 1), ("dev", False), ("y", K), ("added", True)):
            raw = synthetic()
            raw[key][0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                parse(raw, False)
        with self.assertRaises(ValueError):
            parse(dict(synthetic(), extra=np.zeros(2)), False)

    def test_manifest_and_partition_alignment(self):
        raw = synthetic()
        with tempfile.TemporaryDirectory() as folder:
            main, other = Path(folder) / "main.npz", Path(folder) / "other.npz"
            np.savez(main, **raw)
            np.testing.assert_array_equal(load(main, False).y, raw["y"])
            fold = (raw["fold"] + raw["id"] % 2) % 5
            np.savez(other, id=raw["id"], fold=fold)
            np.testing.assert_array_equal(repartition(load(main, False), other).fold, fold)
            np.savez(other, id=raw["id"][::-1], fold=fold)
            with self.assertRaises(ValueError):
                repartition(load(main, False), other)
            np.savez(other, id=raw["id"], fold=4 - raw["fold"])
            with self.assertRaises(ValueError):
                repartition(load(main, False), other)

    def test_cross_partition_comparison_rejects_other_pool(self):
        first = parse(synthetic(), False)
        other = parse(synthetic(), False)
        other.ids[0] = -1
        with self.assertRaises(ValueError):
            run_main(first, other, seeds=(17,), cfg=SMOKE)

    def test_group_isolation_including_added(self):
        raw = synthetic(True)
        d = parse(raw, True)
        seen = []
        for (base, a), (full, b) in zip(d.splits(), d.splits(True)):
            np.testing.assert_array_equal(a, b)
            self.assertFalse(d.added[base].any())
            self.assertTrue(d.added[full].any())
            self.assertFalse(np.intersect1d(d.group[full], d.group[b]).size)
            seen.extend(b)
        np.testing.assert_array_equal(sorted(seen), np.flatnonzero(~d.added))
        raw["fold"][np.flatnonzero(raw["added"])[0]] = 1
        with self.assertRaises(ValueError):
            parse(raw, True)

    def test_pool_tracks_then_time(self):
        x = torch.tensor([[[[2.0], [8.0]], [[4.0], [999.0]]]])
        m = torch.tensor([[[True, True], [True, False]]])
        stream = Stream(x, m, torch.zeros_like(m, dtype=torch.float))
        self.assertEqual(stream.pool()[0].item(), 5.5)
        m.fill_(False)
        self.assertEqual(stream.pool()[0].item(), 0.0)


class FitTests(unittest.TestCase):
    def test_fit_only_normalization(self):
        d = parse(synthetic(), False)
        fit, hold = next(d.splits())
        stream = d.streams["G"]
        ref = standardize(stream, fit)
        stream.x[hold] += 1000
        torch.testing.assert_close(standardize(stream, fit)[fit], ref[fit])
        x = np.array([[1.0, 0.0], [3.0, 0.0], [99.0, 0.0], [2.0, 4.0]])
        a = transform([(x, np.array([1, 1, 0, 1], bool))], np.arange(3), np.arange(4))
        np.testing.assert_allclose(a, [[-1, 0], [1, 0], [0, 0], [0, 1]])

    def test_outer_labels_cannot_change_selection_or_predictions(self):
        d = parse(synthetic(), False)
        train, hold = next(d.splits())
        ix = assignments(d.y, d.source, train, 17)
        self.assertTrue((ix[hold] == -1).all())
        self.assertEqual(set(ix[train]), {0, 1, 2})
        pooled = [tuple(v.numpy() for v in d.streams[k].pool()) for k in "AF"]
        for method in GRID:
            left, right = [], []
            original = nested(d, pooled, method, train, hold, 17, left)
            d.y[hold] = (d.y[hold] + 1) % K
            changed = nested(d, pooled, method, train, hold, 17, right)
            self.assertEqual(left, right)
            self.assertEqual(len(left[0]["candidates"]), 5)
            np.testing.assert_allclose(changed, original)

    def test_tie_break(self):
        for grid in GRID.values():
            rows = [{"value": v, "macro_f1": 0.2, "uar": 0.1} for v in grid]
            self.assertEqual(choose(rows), grid[0])
            rows[2]["uar"] = 0.5
            self.assertEqual(choose(rows), grid[2])

    def test_parameter_budgets(self):
        dims = {"F": 512, "A": 768, "G": 384}
        for arm, matched, count in (
            ("AF", False, 1476863),
            ("AF", True, 2140903),
            ("GAF", False, 2140927),
            ("G", False, 681727),
        ):
            m = Fusion(dims, arm, 17, matched=matched)
            self.assertEqual(sum(p.numel() for p in m.parameters()), count)
        self.assertEqual(sum(p.numel() for p in Additive(384).parameters()), 100359)

    def test_initial_functions_and_masked_tokens(self):
        d = parse(synthetic(), False)
        af = Fusion(d.dimensions, "AF", 42, SMOKE)
        wide = Fusion(d.dimensions, "AF", 42, SMOKE, matched=True)
        rows = np.arange(12)
        logits = af(d.streams, rows)
        torch.testing.assert_close(logits, wide(d.streams, rows))
        d.streams["G"].x.fill_(99)
        face = d.streams["F"]
        face.x[~face.valid] = 777
        torch.testing.assert_close(logits, af(d.streams, rows))
        delta = Additive(6, 8)(torch.randn(len(rows), 6))
        torch.testing.assert_close(logits, logits + delta)


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_confidence_one(self):
        y = np.arange(K)
        p = np.eye(K)
        p[0] = p[1]
        result = calibration(y, p)
        self.assertAlmostEqual(result["ece"], 1 / K)
        self.assertAlmostEqual(result["brier"], 2 / K)
        self.assertAlmostEqual(result["nll"], -np.log(1e-15) / K)
        self.assertEqual(result["reliability"][0]["bin"], 14)
        with self.assertRaises(ValueError):
            calibration(y, 2 * p)
        self.assertAlmostEqual(
            scores(y, p.argmax(1))["macro_f1"], f1_score(y, p.argmax(1), average="macro")
        )
        np.testing.assert_allclose(late(np.eye(K), p)[0, :2], [2 / 3, 1 / 3])

    def test_shared_changes(self):
        y = np.array([0, 1, 2])
        before = np.array([[1, 1, 1], [1, 1, 2]])
        after = np.array([[0, 2, 2], [0, 0, 2]])
        self.assertEqual(changes(y, before, after), {"corrected": 1, "damaged": 1, "net": 0})

    def test_bootstrap_paired_within_fold(self):
        d = parse(synthetic(True), True)
        old = ~d.added
        y, f, g = d.y[old], d.fold[old], d.group[old]
        alt = (y + 1) % K
        first, second = np.stack([y, alt]), np.stack([alt, y])
        zero = cluster_interval(y, f, g, first, second, 103)
        np.testing.assert_allclose(zero["ci95"], [0, 0])
        self.assertAlmostEqual(cluster_interval(y, f, g, alt, y, 10)["delta"], 1)
        with self.assertRaises(ValueError):
            cluster_interval(y, f, g * 0, alt, y, 10)

    def test_end_to_end(self):
        with threadpool_limits(limits=1):
            a = run_main(parse(synthetic(), False), seeds=(42,), cfg=SMOKE)
            b = run_grouped(parse(synthetic(True), True), seeds=(17, 42), cfg=SMOKE, draws=25)
        json.dumps([a, b], allow_nan=False)
        run = a["runs"][0]
        self.assertEqual(len(run["folds"]), 5)
        self.assertEqual(len(run["folds"][0]["selection"]), 21)
        self.assertIn("ece", run["scores"]["lr_AF"])
        self.assertNotIn("ece", run["scores"]["ridge_AF"])
        self.assertNotIn("ece", run["scores"]["svm_AF"])
        for item in b["runs"]:
            self.assertEqual(set(item["scores"]), {"original", "AF", "GAF", "direct"})
            for metrics in item["scores"].values():
                self.assertEqual(np.sum(metrics["confusion"]), sum(b["original_counts"]))


if __name__ == "__main__":
    unittest.main()
