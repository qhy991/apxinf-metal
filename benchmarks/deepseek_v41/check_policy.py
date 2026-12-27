"""Verify proposal depth and target prefix selection."""

import math
import unittest

from mtp_policy import commit, width


class CommitChecks(unittest.TestCase):
    def test_agreement_includes_bonus(self):
        self.assertEqual(commit([8, 98, 48], [8, 98, 48, 2], 10), [8, 98, 48, 2])

    def test_late_rejection_ends_block(self):
        self.assertEqual(commit([17, 2, 8], [17, 13, 8, 99], 10), [17, 13])

    def test_first_rejection_and_zero_width(self):
        self.assertEqual(commit([7, 6], [9, 6, 8], 10), [9])
        self.assertEqual(commit([], [62], 1), [62])

    def test_eos_ends_verified_prefix(self):
        self.assertEqual(commit([73, 1], [73, 1, 2], 3), [73, 1])
        self.assertEqual(commit([54], [1, 73], 2), [1])
        self.assertEqual(commit([1], [55, 11], 2), [55])

    def test_budget_and_invalid_extent(self):
        self.assertEqual(commit([9, 7], [9, 7, 3], 2), [9, 7])
        with self.assertRaises(ValueError):
            commit([5], [5], 2)
        with self.assertRaises(ValueError):
            commit([], [9], 0)


class DepthChecks(unittest.TestCase):
    def test_cap_reserves_bonus(self):
        self.assertEqual(width([1.0] * 5, 5, 4, 0.1), 3)
        self.assertEqual(width([1.0] * 5, 2, 10, 0.9), 2)
        self.assertEqual(width([1.0] * 5, 5, 1, 0.5), 0)

    def test_product_stops_at_first_failure(self):
        self.assertEqual(width([0.5, 0.5, 0.9, 1.0], 4, 8, 0.25), 2)
        self.assertEqual(width([0.2, 1.0, 1.0], 3, 8, 0.7), 0)

    def test_non_probability(self):
        for bad in (math.nan, math.inf, -0.01, 1.0001):
            with self.subTest(confidence=bad):
                with self.assertRaises(ValueError):
                    width([bad], 1, 2, 0.4)


if __name__ == "__main__":
    unittest.main()
