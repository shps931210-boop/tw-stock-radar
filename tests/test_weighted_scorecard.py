"""2026-12-16 到期對帳照實際建議權重：名單記下權重、組合報酬照權重平均、等權前 10 名照舊保留。"""
import unittest
from unittest import mock

from app import fair_compare as fc
from app import maturity_report as mr
from tests.test_v22 import _D


class WeightedBasis(unittest.TestCase):
    def test_weights_change_portfolio_return(self):
        D = _D(gap_last=False)
        d = D["dates"]
        eq = fc.basis(D, ["A", "B"], d[5], d[-1], "open", {}, d[5:-1])
        wa = fc.basis(D, ["A", "B"], d[5], d[-1], "open", {}, d[5:-1], {"A": 90, "B": 10})
        ra = (D["adj"]["A"].at[d[-1], "open"] / D["adj"]["A"].at[d[5], "open"] - 1 - fc.COST) * 100
        rb = (D["adj"]["B"].at[d[-1], "open"] / D["adj"]["B"].at[d[5], "open"] - 1 - fc.COST) * 100
        self.assertAlmostEqual(wa["net"], round(0.9 * ra + 0.1 * rb, 2), places=2)
        self.assertAlmostEqual(eq["net"], round((ra + rb) / 2, 2), places=2)
        self.assertTrue(wa["weighted"])
        self.assertNotIn("weighted", eq)

    def test_zero_weights_fall_back_to_equal(self):
        D = _D(gap_last=False)
        d = D["dates"]
        a = fc.basis(D, ["A", "B"], d[5], d[-1], "open", {}, d[5:-1], {"A": 0, "B": 0})
        b = fc.basis(D, ["A", "B"], d[5], d[-1], "open", {}, d[5:-1])
        self.assertEqual(a["net"], b["net"])


class WeightedCohort(unittest.TestCase):
    def test_unfilled_weight_is_dropped_and_rest_rescaled(self):
        rets = {"A": (0.10, "ok"), "B": (-0.02, "ok")}
        rows = [{"stock_id": "A", "weight": 30}, {"stock_id": "B", "weight": 10}, {"stock_id": "ZZZ", "weight": 60}]
        with mock.patch("app.pit_backtest.hold_return", lambda D, sid, a, b: rets.get(sid, (None, "not_traded"))):
            c = mr._wcohort({}, rows, "x", "y", 0.0, {})
        nets = {x["id"]: x["net"] for x in c["stocks"]}
        self.assertIsNone(nets["ZZZ"])
        self.assertAlmostEqual(c["mean_net"], round((nets["A"] * 30 + nets["B"] * 10) / 40, 2), places=2)
        self.assertEqual(c["weight_filled"], 40)
        self.assertTrue(c["weighted"])

    def test_gate_clears_ineligible_weighted(self):
        r = {"official_weighted": {"on_time": False, "modes": {"stable": {"mean_net": 1.0, "mean_excess": 0.5}}}}
        g = mr.gate(r)
        self.assertIsNone(g["official_weighted"]["modes"]["stable"]["mean_net"])


class AggregateWeighted(unittest.TestCase):
    def test_weighted_average_only_from_batches_that_have_it(self):
        row = {"net": 1.0, "e0050": 0.5, "ex_0050": 0.5, "mdd": -1.0, "taiex": None}
        b1 = {"eligible": True, "modes": {"stable": {"open": row, "close": row, "weighted": {"open": {**row, "ex_0050": 2.0}}}}}
        b2 = {"eligible": True, "modes": {"stable": {"open": row, "close": row}}}
        a = fc.aggregate([b1, b2])
        self.assertEqual(a["stable"]["open"]["batches"], 2)
        self.assertEqual(a["stable"]["weighted_open"]["batches"], 1)
        self.assertEqual(a["stable"]["weighted_open"]["ex_0050"], 2.0)
        self.assertNotIn("weighted_open", a["balanced"])


if __name__ == "__main__":
    unittest.main()
