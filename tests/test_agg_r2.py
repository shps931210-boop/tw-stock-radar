import json
import tempfile
import unittest
from pathlib import Path

from app import agg_r2 as AR


def rows():
    R = []
    for i in range(20):
        R.append({"stock_id": f"A{i}", "ai": {"rec": {"aggressive": {"rank": i + 1, "recommendation_eligibility": "normal"}}}})
    R.append({"stock_id": "R0", "ai": {"rec": {}}})
    R.append({"stock_id": "R1", "ai": {"rec": {}}, "disposition": True})
    return R


class AggR2(unittest.TestCase):
    def test_half_and_half(self):
        R = rows()
        info = AR.apply(R, ["A0", "R0", "R1", "ZZ"], "2026-12-11")
        w = info["weights"]
        self.assertAlmostEqual(w["A0"], 30.0)          # 5% + 25%（R2 只剩 2 檔有效：A0、R0）
        self.assertAlmostEqual(w["R0"], 25.0)
        self.assertNotIn("R1", w)                       # 處置股不放
        self.assertAlmostEqual(sum(w.values()), 100, delta=0.5)
        by = {r["stock_id"]: r for r in R}
        self.assertEqual(by["A0"]["ai"]["rec"]["aggressive"]["rank"], 1)
        self.assertEqual(by["R0"]["ai"]["rec"]["aggressive"]["mix_from"], "r2")
        self.assertEqual(by["A10"]["ai"]["rec"]["aggressive"]["rank"], len(w) + 1)

    def test_thin_r2_dropped_and_r2_only_skips_factor_check(self):
        from app import track
        R = rows()
        R.append({"stock_id": "R2", "ai": {"rec": {}}, "liquidity_grade": "E"})
        by = {r["stock_id"]: r for r in R}
        by["R0"].update(liquidity_grade="C", complete=False, is_common=True)
        info = AR.apply(R, ["R0", "R2"], "2026-12-11")
        self.assertNotIn("R2", info["weights"])          # E 級流動性不放
        self.assertEqual(info["thin_dropped"], ["R2"])
        self.assertTrue(track.eligible(by["R0"], "aggressive"))   # 只靠 R2 入選：AI 因子不齊不影響
        by["A0"].update(liquidity_grade="C", complete=False)
        self.assertFalse(track.eligible(by["A0"], "aggressive"))  # AI 名單的股票仍要因子齊全

    def test_stale_or_missing_r2(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "c.json"
            self.assertEqual(AR.r2_list(p), (None, []))
            p.write_text(json.dumps({"signal_date": "2026-10-01", "picks": [{"stock_id": "1"}]}))
            self.assertEqual(AR.r2_list(p, "2026-12-15")[1], [])
            p.write_text(json.dumps({"signal_date": "2026-12-11", "picks": [{"stock_id": "1"}]}))
            self.assertEqual(AR.r2_list(p, "2026-12-15")[1], ["1"])
            p.write_text(json.dumps({"signal_date": "2026-12-11", "picks": [{"stock_id": "1"}], "s13": ["7", "8"]}))
            self.assertEqual(AR.r2_list(p, "2026-12-15")[1], ["7", "8"])   # 有 S13 就用 S13
        self.assertFalse(AR.apply(rows(), [], None)["used"])


if __name__ == "__main__":
    unittest.main()
