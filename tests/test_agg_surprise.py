import unittest

from app import agg_surprise as AS


def rows(n):
    return [{"stock_id": f"S{i}"} for i in range(n)]


class Reorder(unittest.TestCase):
    def test_surprise_moves_up_within_top(self):
        r = rows(40)
        out = AS.reorder(r, {"S29": 9.0, "S0": -5.0, "S5": 1.0, "S6": 2.0}, top=30)
        ids = [x["stock_id"] for x in out]
        self.assertLess(ids.index("S29"), 29)
        self.assertGreater(ids.index("S0"), 0)
        self.assertEqual(ids[30:], [f"S{i}" for i in range(30, 40)])   # 30 名以外不動
        self.assertEqual(sorted(ids), sorted(x["stock_id"] for x in r))

    def test_no_surprise_keeps_order(self):
        r = rows(12)
        self.assertEqual(AS.reorder(r, {}), r)

    def test_missing_counts_as_middle(self):
        r = rows(3)
        out = [x["stock_id"] for x in AS.reorder(r, {"S2": 1.0, "S1": -1.0}, top=3)]
        self.assertEqual(out[0], "S0")


if __name__ == "__main__":
    unittest.main()
