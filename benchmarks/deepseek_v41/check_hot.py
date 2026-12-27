"""Check cache selection and residency without using a model or a prior answer."""

from unittest import TestCase

from locality import History
from residency import Pinned
from hot import pages_in_core
from scales import PAGE, WEIGHTS


class Selection(TestCase):
    def test_no_future_and_only_known_local_keys(self):
        state = History(rows=1, ahead=3, threshold=0.6)
        slots = {(1, 3): 0, (1, 7): 1, (2, 9): 2}
        hot = {(1, 3)}
        for _ in range(4):
            state.begin(hot)
            self.assertFalse(state.predict(1, slots, hot))
            state.observed([(1, 3), (1, 5), (1, 7), (2, 9)])
        state.begin(hot)
        self.assertEqual(state.predict(1, slots, hot), [(1, 7)])
        self.assertEqual(state.predict(2, slots, hot), [(2, 9)])
        self.assertFalse(state.predict(40, slots, hot))
        self.assertFalse(state.predict(1, {}, hot))

    def test_bounded_history(self):
        state = History(rows=2, ahead=0)
        for _ in range(28):
            state.begin(set())
            state.observed([(0, 2), (0, 3), (1, 9)])
            self.assertLessEqual(len(state.eligible), 2)
            self.assertFalse(state.predict(1, {(1, 9): 0}, {}))
        self.assertEqual(len(state.eligible), 2)

    def test_page_lifetime(self):
        for invalid in (0, 65):
            with self.assertRaises(ValueError):
                Pinned(invalid)
        x = Pinned(1)
        try:
            self.assertEqual(x.data.nbytes, WEIGHTS)
            self.assertEqual(pages_in_core(x.data), WEIGHTS // PAGE)
        finally:
            x.release()
        self.assertTrue(x.area.closed)
        self.assertIsNone(x.data)
