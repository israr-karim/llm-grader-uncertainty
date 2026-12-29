import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gd.signals import (is_valid, item_signals, mean_verbal_uncertainty, normalised_entropy, parse_reply,
                        resolution, spread, verbal_uncertainty)
from gd.stats import auroc, auroc_ci, auroc_diff_ci, cv_oof_logistic, qwk


class Parse(unittest.TestCase):
    def test_normal_reply(self):
        self.assertEqual(parse_reply("Score: 2\nConfidence: 80", 0, 3), (2, 0.8))

    def test_last_value_wins_and_percent(self):
        self.assertEqual(parse_reply("Score: 1 ... actually\nScore: 3\nConfidence: 55%", 0, 3), (3, 0.55))

    def test_out_of_range_is_none_not_clipped(self):
        self.assertEqual(parse_reply("Score: 4\nConfidence: 150", 0, 3), (None, None))

    def test_fraction_and_unit_interval_confidence_are_missing(self):
        # Seen in a dry run: "Confidence: 4/5" must not become 4%.
        self.assertEqual(parse_reply("Score: 4\nConfidence: 4/5", 1, 5), (4, None))
        self.assertEqual(parse_reply("Score: 4\nConfidence: 0.85", 1, 5), (4, None))
        self.assertEqual(parse_reply("Score: 4\nConfidence: 62.5", 1, 5), (4, 0.625))

    def test_missing(self):
        self.assertEqual(parse_reply("I think it deserves a two.", 0, 3), (None, None))

    def test_verbal(self):
        self.assertAlmostEqual(verbal_uncertainty(0.8), 0.2)
        self.assertIsNone(verbal_uncertainty(None))


class Signals(unittest.TestCase):
    def test_entropy_bounds(self):
        self.assertAlmostEqual(normalised_entropy({0: 1, 1: 1, 2: 1, 3: 1}), 1.0)
        self.assertAlmostEqual(normalised_entropy({0: 1, 1: 0, 2: 0}), 0.0)
        # unnormalised input is renormalised
        self.assertAlmostEqual(normalised_entropy({0: 0.2, 1: 0.2}), 1.0)

    def test_spread(self):
        self.assertEqual(spread([2, 2, 2]), 0.0)
        self.assertAlmostEqual(spread([1, 3]), 1.0)
        self.assertIsNone(spread([2, None]))


class Auroc(unittest.TestCase):
    def test_perfect_reversed_and_ties(self):
        y = [0, 0, 1, 1]
        self.assertEqual(auroc(y, [1, 2, 3, 4]), 1.0)
        self.assertEqual(auroc(y, [4, 3, 2, 1]), 0.0)
        self.assertEqual(auroc(y, [5, 5, 5, 5]), 0.5)
        self.assertTrue(math.isnan(auroc([1, 1], [1, 2])))

    def test_known_value(self):
        # pairs (pos, neg): (2,1)>, (2,3)<, (4,1)>, (4,3)>  -> 3/4
        self.assertEqual(auroc([1, 0, 1, 0], [2, 1, 4, 3]), 0.75)

    def test_ci_contains_point_and_diff_of_identical_is_zero(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 300)
        x = y + rng.normal(0, 1, 300)
        p, lo, hi = auroc_ci(y, x, n_resamples=300)
        self.assertTrue(lo <= p <= hi)
        self.assertEqual(auroc_diff_ci(y, x, x, n_resamples=50), (0.0, 0.0, 0.0))

    def test_cv_logistic_finds_signal_and_ignores_noise(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 400)
        strata = np.where(np.arange(400) % 2, "a", "b")
        good = cv_oof_logistic((y + rng.normal(0, 0.5, 400))[:, None], y, strata)
        noise = cv_oof_logistic(rng.normal(0, 1, (400, 1)), y, strata)
        self.assertFalse(np.isnan(good).any())
        self.assertGreater(auroc(y, good), 0.85)
        self.assertLess(abs(auroc(y, noise) - 0.5), 0.1)


class Kappa(unittest.TestCase):
    def test_qwk(self):
        self.assertEqual(qwk([0, 1, 2, 3], [0, 1, 2, 3], 0, 3), 1.0)
        self.assertLess(qwk([0, 1, 2, 3], [3, 2, 1, 0], 0, 3), 0)


def _rows(sample_confs, sample_scores=(2, 2, 2, 2, 2), para_scores=(2, 2, 2), mass=1.0):
    rows = [{"kind": "probe", "variant": "base", "probs": {"1": 0.1, "2": 0.8, "3": 0.1}, "mass_on_scores": mass},
            {"kind": "greedy", "variant": "base", "score": 2, "confidence": 0.9}]
    rows += [{"kind": "greedy", "variant": f"v{i}", "score": s, "confidence": None} for i, s in enumerate(para_scores, 1)]
    rows += [{"kind": "sample", "variant": "base", "score": s, "confidence": c} for s, c in zip(sample_scores, sample_confs)]
    return rows


class ItemSignals(unittest.TestCase):
    def test_s1_is_mean_of_sampled_confidences_not_greedy(self):
        sig = item_signals(_rows([0.9, 0.8, 1.0, 0.9, 0.9]))
        self.assertAlmostEqual(sig["S1_verbal"], 0.1)
        self.assertEqual(sig["greedy_confidence"], 0.9)
        self.assertTrue(is_valid(sig))

    def test_missing_sampled_confidence_invalidates_s1(self):
        self.assertIsNone(mean_verbal_uncertainty([0.9, None]))
        self.assertIsNone(mean_verbal_uncertainty([]))
        self.assertFalse(is_valid(item_signals(_rows([0.9, None, 1.0, 0.9, 0.9]))))

    def test_paraphrases_need_no_confidence_and_spreads(self):
        sig = item_signals(_rows([0.9] * 5, sample_scores=(1, 2, 2, 2, 3), para_scores=(2, 2, 2)))
        self.assertEqual(sig["S4_rubric_sd"], 0.0)
        self.assertAlmostEqual(sig["S3_sample_sd"], math.sqrt(0.4))

    def test_low_probe_mass_invalidates_s2(self):
        self.assertIsNone(item_signals(_rows([0.9] * 5, mass=0.3))["S2_entropy"])

    def test_resolution(self):
        r = resolution([0.0, 0.0, 0.0, 0.5])
        self.assertEqual((r["n_distinct"], r["share_at_mode"], r["share_zero"]), (2, 0.75, 0.75))


if __name__ == "__main__":
    unittest.main()
