"""2026-12-05 穩健、均衡型照 0050 產業比重挑股（app/sector_pick.py）。"""
import json
import tempfile
import unittest
from pathlib import Path

from app import sector_pick as SP


def row(i, ind, cap, rank, liq="A"):
    return {"stock_id": f"{i:04d}", "is_common": True, "industry": ind, "market_cap": cap, "close": 50, "avg_value_20": 1e9,
            "liquidity_grade": liq, "ai": {"modes": {m: {"rank": rank} for m in ("stable", "balanced", "aggressive")},
                                           "rec": {m: {"rank": rank, "recommendation_eligibility": "normal"} for m in ("stable", "balanced", "aggressive")}}}


class Sector(unittest.TestCase):
    def rows(self):
        # 前 50 大：40 檔電子（市值大）、10 檔金融 → 電子約 8 成
        R = [row(i, "電子", 1000 - i, i + 1) for i in range(40)] + [row(100 + i, "金融", 200 - i, 200 + i) for i in range(10)]
        R += [row(300 + i, "航運", 1, 500 + i) for i in range(5)]   # 小市值，不在前 50
        return R

    def test_weights_follow_top50_industry(self):
        w = SP.weights(self.rows(), "balanced")
        ele = sum(x for s, x in w.items() if int(s) < 100)
        self.assertGreater(ele, 0.8)
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertFalse(any(int(s) >= 300 for s in w))     # 前 50 大沒有航運，就不挑航運

    def test_apply_ranks_sector_names_first_and_skips_aggressive(self):
        R = self.rows()
        with tempfile.TemporaryDirectory() as t:
            info = SP.apply(R, picks=Path(t))
        by = {r["stock_id"]: r for r in R}
        top = sorted((r for r in R if r["ai"]["rec"]["balanced"].get("weight")), key=lambda r: r["ai"]["rec"]["balanced"]["rank"])
        self.assertEqual([r["ai"]["rec"]["balanced"]["rank"] for r in top], list(range(1, len(top) + 1)))
        self.assertIn("balanced", info["modes"])
        self.assertNotIn("weight", by["0000"]["ai"]["rec"]["aggressive"])

    def test_low_liquidity_not_picked(self):
        R = self.rows()
        R[0]["liquidity_grade"] = "D"
        self.assertNotIn("0000", SP.weights(R, "balanced"))

    def test_buffer_keeps_previous_within_2k(self):
        R = self.rows()
        base = SP.weights(R, "stable")
        n_ele = sum(1 for s in base if int(s) < 100)
        held = f"{n_ele + 2:04d}"   # 電子產業排名在名額外、但在 2 倍名額內
        far = f"{2 * n_ele + 5:04d}"  # 超出 2 倍名額
        w = SP.weights(R, "stable", {held, far})
        self.assertIn(held, w)
        self.assertNotIn(far, w)
        self.assertEqual(sum(1 for s in w if int(s) < 100), n_ele)   # 檔數不變：擠掉的是排最後的那檔
        self.assertNotIn(f"{n_ele - 1:04d}", w)

    def test_previous_reads_latest_before_date_and_balanced_unbuffered(self):
        R = self.rows()
        for r in R:
            r["date"] = "2026-12-05"
        n_ele = sum(1 for s in SP.weights(R, "stable") if int(s) < 100)
        held = f"{n_ele + 1:04d}"
        with tempfile.TemporaryDirectory() as t:
            pk = Path(t)
            (pk / "2026-12-04.v1.json").write_text(json.dumps({"rec_picks": {"stable": [{"stock_id": held}], "balanced": [{"stock_id": held}]}}))
            (pk / "2026-12-05.v1.json").write_text(json.dumps({"rec_picks": {"stable": [{"stock_id": "0045"}]}}))   # 同一天的不算
            self.assertEqual(SP.previous("stable", "2026-12-05", pk), {held})
            info = SP.apply(R, picks=pk)
        self.assertIn(held, info["modes"]["stable"]["weights"])
        self.assertEqual(info["modes"]["stable"]["buffer"]["kept"], [held])
        self.assertNotIn("buffer", info["modes"]["balanced"])        # 均衡自己的名單不加緩衝
        self.assertAlmostEqual(info["modes"]["balanced"]["weights"][held], info["modes"]["stable"]["weights"][held] / 2, delta=0.1)


if __name__ == "__main__":
    unittest.main()


class Issue(unittest.TestCase):
    def test_stable_drops_issuers_balanced_keeps(self):
        R = Sector().rows()
        with tempfile.TemporaryDirectory() as t:
            info = SP.apply(R, picks=Path(t), issued={"0000"})
        by = {r["stock_id"]: r for r in R}
        self.assertNotIn("0000", info["modes"]["stable"]["weights"])
        self.assertIn("0000", info["modes"]["balanced"]["weights"])
        self.assertEqual(info["modes"]["stable"]["issue_excluded"], ["0000"])
        self.assertIn("issue_excluded", by["0000"]["ai"]["rec"]["stable"])

    def test_balanced_drops_leverage(self):
        R = Sector().rows()
        with tempfile.TemporaryDirectory() as t:
            info = SP.apply(R, picks=Path(t), issued={"0000"}, lev={"0000"})
        self.assertNotIn("0000", info["modes"]["stable"]["weights"])
        self.assertNotIn("0000", info["modes"]["balanced"]["weights"])

    def test_issuers_from_share_capital(self):
        import sqlite3
        from unittest import mock
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.db"
            con = sqlite3.connect(p)
            con.execute("CREATE TABLE financials (stock_id TEXT, period TEXT, share_capital REAL)")
            con.executemany("INSERT INTO financials VALUES (?,?,?)", [
                ("A", "2025-Q2", 100), ("A", "2026-Q2", 120),   # +20% → 剔除
                ("B", "2025-Q2", 100), ("B", "2026-Q2", 105),   # +5%
                ("C", "2025-Q3", 100), ("C", "2026-Q3", 200)])  # Q3 還不能用（11/15 之後）
            con.commit(); con.close()
            from app import db
            with mock.patch.object(db, "connect", lambda name: sqlite3.connect(p)):
                got = SP.issuers("x.db", "2026-09-01")
        self.assertEqual(got, {"A"})

    def test_leverage_up(self):
        import sqlite3
        from unittest import mock
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.db"
            con = sqlite3.connect(p)
            con.execute("CREATE TABLE financials (stock_id TEXT, period TEXT, total_liabilities REAL, total_assets REAL)")
            con.executemany("INSERT INTO financials VALUES (?,?,?,?)", [
                ("A", "2025-Q2", 30, 100), ("A", "2026-Q2", 45, 100),   # 0.30 → 0.45 → 剔除
                ("B", "2025-Q2", 30, 100), ("B", "2026-Q2", 35, 100),   # +0.05
                ("C", "2025-Q3", 10, 100), ("C", "2026-Q3", 90, 100)])  # Q3 還不能用
            con.commit(); con.close()
            from app import db
            with mock.patch.object(db, "connect", lambda name: sqlite3.connect(p)):
                got = SP.leverage_up("x.db", "2026-09-01")
        self.assertEqual(got, {"A"})


class CashProfit(unittest.TestCase):
    def test_order_blends_rank_and_cp(self):
        self.assertEqual(SP._order(["a", "b", "c"], {}), ["a", "b", "c"])
        got = SP._order(["a", "b", "c"], {"a": -1.0, "b": 1.0})   # c 沒資料當中間
        self.assertEqual(got, ["b", "a", "c"])

    def test_cp_only_stable(self):
        R = Sector().rows()
        cp = {r["stock_id"]: (1.0 if r["stock_id"] == "0012" else 0.0) for r in R}
        with tempfile.TemporaryDirectory() as t:
            base = SP.apply([dict(r, ai=json.loads(json.dumps(r["ai"]))) for r in R], picks=Path(t))
            info = SP.apply(R, picks=Path(t), cp=cp)
        self.assertNotIn("0012", base["modes"]["stable"]["weights"])
        self.assertIn("0012", info["modes"]["stable"]["weights"])
        self.assertNotIn("0012", SP.weights(R, "balanced"))   # 均衡自己的名單不套用現金獲利排序


class Mix(unittest.TestCase):
    def test_balanced_is_half_stable_half_own(self):
        R = Sector().rows()
        ws, wb = SP.weights(R, "stable"), SP.weights(R, "balanced")
        with tempfile.TemporaryDirectory() as t:
            info = SP.apply(R, picks=Path(t), cp={"0012": 1.0})
        got = info["modes"]["balanced"]["weights"]
        self.assertAlmostEqual(sum(got.values()), 100, delta=0.5)
        self.assertIn("0012", got)                     # 穩健名單的股票也進均衡
        by = {r["stock_id"]: r for r in R}
        self.assertEqual(by["0012"]["ai"]["rec"]["balanced"]["mix_from"], "stable")
        top = sorted(got, key=lambda s: by[s]["ai"]["rec"]["balanced"]["rank"])
        self.assertEqual([by[s]["ai"]["rec"]["balanced"]["rank"] for s in top], list(range(1, len(top) + 1)))


class Sue(unittest.TestCase):
    def test_order_three_way(self):
        got = SP._order(["a", "b", "c"], {"a": 0.0, "b": 0.0, "c": 0.0}, {"c": 5.0, "a": -5.0})
        self.assertEqual(sorted(got), ["a", "b", "c"])
        self.assertLess(got.index("c"), 2)
        self.assertEqual(SP._order(["a", "b", "c"], {"a": 1.0, "b": 0.0, "c": 0.0}, {}), SP._order(["a", "b", "c"], {"a": 1.0, "b": 0.0, "c": 0.0}))

    def test_sue_changes_stable_only(self):
        R = Sector().rows()
        cp = {r["stock_id"]: 0.0 for r in R}
        sue = {"0013": 9.0}
        base = SP.weights(R, "stable", cp=cp)
        w = SP.weights(R, "stable", cp=cp, sue=sue)
        self.assertNotIn("0013", base)
        self.assertIn("0013", w)
