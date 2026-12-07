import copy
import unittest

import numpy as np

from neural_rx.benchmark.frozen import rates
from neural_rx.benchmark.plan import calibrate_condition
from neural_rx.benchmark.scoring import block_error_rate, method_summary, payload_error_flags


class PooledScoringTest(unittest.TestCase):
    def test_payload_and_crc_flags_exclude_inactive_users_and_preserve_batches(self):
        truth = np.zeros((4, 2, 3), np.int8)
        hard = truth.copy()
        hard[[1, 3], :, 1] = 1
        crc = np.array([[1, 1], [1, 1], [0, 0], [0, 0]], bool)
        active = np.array([[1, 0]] * 4, bool)
        expected_errors = np.array([[0, 0], [1, 0], [0, 0], [1, 0]], bool)
        expected_disagreement = np.array([[0, 0], [1, 0], [1, 0], [0, 0]], bool)
        for index in (slice(None), 0, 1, 2, 3):
            errors, disagreement = payload_error_flags(hard[index], crc[index], truth[index], active[index])
            np.testing.assert_array_equal(errors, expected_errors[index])
            np.testing.assert_array_equal(disagreement, expected_disagreement[index])

    def test_payload_flags_reject_shapes_that_would_broadcast_across_users(self):
        hard = np.zeros((2, 3), bool)
        for truth, crc, active in ((hard[:1], [1, 1], [1, 1]),
                                   (hard, [[1], [1]], [1, 1]),
                                   (hard, [1, 1], [1])):
            with self.subTest(truth=truth.shape, crc=crc, active=active), self.assertRaises(ValueError):
                payload_error_flags(hard, crc, truth, active)

    def test_empty_sample_handling_is_shared_without_fabricating_zero_errors(self):
        result = block_error_rate([1, 0, -1], [2, 0, 2], allow_empty=True)
        np.testing.assert_allclose(result, [.5, np.nan, -.5], equal_nan=True)
        with self.assertRaises(ValueError):
            block_error_rate([1, 0], [2, 0])
        with self.assertRaises(ValueError):
            block_error_rate([0], [-1], allow_empty=True)

    def setUp(self):
        active = np.ones((1, 2, 4, 2), bool)
        active[0, 1, 1:, 1] = False
        left = np.zeros((1, 1, 2, 4, 2), bool)
        right = left.copy()
        left[0, 0, 0, :3, 0] = True
        right[0, 0, 1, :2, 0] = True
        self.arrays = dict(active=active, errors_a=left, errors_b=right)
        self.protocol = {
            "statistics": {"primary_snr_point": "anchor"},
            "stages": {"development": {"num_tbs": 4, "scoring_window": [1, 4],
                "condition_names": ["schedule"], "snr_points": ["anchor"]}},
            "core_conditions": ["schedule"],
        }

    def test_report_and_summary_agree_with_unequal_episode_sizes(self):
        reported = rates(self.arrays, ["a", "b"], 1)
        summaries = {m: method_summary([self.arrays], m, self.protocol, "development")
                     for m in ("a", "b")}
        for method, expected in (("a", 3/13), ("b", 2/13)):
            self.assertAlmostEqual(reported[method][0][0], expected)
            self.assertAlmostEqual(summaries[method]["core_tbler"], expected)

    def test_inactive_blocks_and_empty_episodes_do_not_dilute_error_rate(self):
        arrays = copy.deepcopy(self.arrays)
        arrays["active"][0, 1] = False
        arrays["errors_a"][0, 0, 1] = True
        self.assertAlmostEqual(rates(arrays, ["a"], 1)["a"][0][0], 3/8)
        arrays["active"][:] = False
        with self.assertRaisesRegex(ValueError, "no active"):
            method_summary([arrays], "a", self.protocol, "development")

    def test_counts_pool_across_runs_before_division(self):
        other = copy.deepcopy(self.arrays)
        other["active"][:] = False
        other["active"][..., 0, 0] = True
        other["errors_a"][:] = other["active"][:, None]
        other["errors_b"][:] = False
        summary = method_summary([self.arrays, other], "a", self.protocol, "development")
        self.assertAlmostEqual(summary["core_tbler"], 5/15)

    def test_conditions_pool_transmitted_blocks_without_equal_condition_weight(self):
        arrays = {key: np.repeat(value, 2, axis=0) for key, value in self.arrays.items()}
        arrays["active"][1] = False
        arrays["active"][1, 0, 0, 0] = True
        protocol = copy.deepcopy(self.protocol)
        protocol["core_conditions"].append("other")
        protocol["stages"]["development"]["condition_names"].append("other")
        summary = method_summary([arrays], "a", protocol, "development")
        self.assertAlmostEqual(summary["per_condition_tbler"]["other"], 1.)
        self.assertAlmostEqual(summary["core_tbler"], 4/14)

    def test_calibration_raw_rates_are_exact_counts_including_zero_errors(self):
        points = [dict(snr_db=i, errors=errors, blocks=100) for i, errors in enumerate([20, 0, 0])]
        result = calibrate_condition(points, .1)
        self.assertEqual(result["raw_tbler"], [.2, 0., 0.])
        self.assertTrue(result["target_bracketed"])
        self.assertAlmostEqual(result["snr_at_target_db"], .5)


if __name__ == "__main__":
    unittest.main()
