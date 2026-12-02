"""2026-12-01 今天的建議（app/advice.py）：沒有證據贏 0050 時建議以 0050 為主；規則要前瞻 ≥5 批、平均贏、過半贏才算有優勢。"""
import json
import tempfile
import unittest
from pathlib import Path

from app import advice


def _w(root: Path, rel: str, obj) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False), "utf-8")


def _pit(stable=80.0, bench=566.0):
    return {"start": "2019-08-01", "data_end": "2026-10-30",
            "modes": {"stable": {"name": "穩健型", "top": {"10": {"total": stable, "mdd": -40, "win_vs_bench": 43, "bench_total": bench}}}}}


class Edge(unittest.TestCase):
    def test_needs_five_batches_positive_mean_and_majority(self):
        self.assertFalse(advice.edge({"matured": 4, "mean_excess": 3.0, "beat_share": 75}))
        self.assertFalse(advice.edge({"matured": 5, "mean_excess": -0.1, "beat_share": 80}))
        self.assertFalse(advice.edge({"matured": 5, "mean_excess": 2.0, "beat_share": 50}))
        self.assertTrue(advice.edge({"matured": 5, "mean_excess": 0.5, "beat_share": 60}))
        self.assertFalse(advice.edge({"matured": 0, "mean_excess": None, "beat_share": None}))


class Build(unittest.TestCase):
    def test_no_evidence_recommends_0050(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _w(root, "history/backtest/ai_pit.json", _pit())
            _w(root, "history/predictions/scorecard.json", {"first": "2026-10-16", "last": "2026-12-01", "horizons": {"20": {"v21": {"n": 10, "top10_net_excess": -7.97}}}})
            a = advice.build(root)
        self.assertEqual(a["stance"], "use_0050")
        self.assertIn("0050", a["headline"])
        self.assertFalse(a["backtest"]["any_beat"])
        self.assertEqual([r["need"] for r in a["rules"]], [5, 5, 5, 5])

    def test_missing_files_still_recommend_0050(self):
        with tempfile.TemporaryDirectory() as d:
            a = advice.build(Path(d))
        self.assertEqual(a["stance"], "use_0050")
        self.assertIsNone(a["backtest"])

    def test_rule_edge_shows_but_is_not_official_without_user(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _w(root, "history/predictions/announce/results.json",
               {"summary": {"R2": {"sealed": 6, "matured": 5, "mean_excess": 1.2, "beat_share": 60.0}}})
            a = advice.build(root)
        self.assertEqual(a["stance"], "edge")
        self.assertEqual(a["edge_rules"], ["R2"])
        self.assertFalse(a["rules"][0]["official"])      # 升級成正式建議要使用者同意

    def test_backtest_win_alone_is_not_enough(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _w(root, "history/backtest/ai_pit.json", _pit(stable=700.0))
            _w(root, "history/predictions/scorecard.json", {"horizons": {"20": {"v21": {"n": 3, "top10_net_excess": 2.0}}}})
            self.assertEqual(advice.build(root)["stance"], "use_0050")   # 真實到期不到 5 批
            _w(root, "history/predictions/scorecard.json", {"horizons": {"20": {"v21": {"n": 6, "top10_net_excess": 2.0}}}})
            self.assertEqual(advice.build(root)["stance"], "picks")


class R2Block(unittest.TestCase):
    def test_current_month_vs_0050(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _w(root, "history/backtest/announce.json", {"results": {"R2": {"dev_excess": 2.97, "holdout_excess": 5.3, "passed": True}}})
            _w(root, "history/predictions/announce/current.json",
               {"signal_date": "2026-11-11", "bench_since_entry": -10.0,
                "picks": [{"stock_id": "1101", "since_entry": -20.0}, {"stock_id": "2330", "since_entry": 0.0}, {"stock_id": "9999", "since_entry": None}]})
            r = advice.build(root)["r2"]
        self.assertTrue(r["backtest"]["passed"])
        self.assertEqual(r["current"]["avg_since_entry"], -10.0)      # 沒有價格的不算
        self.assertEqual(r["current"]["excess_since_entry"], 0.0)

    def test_absent(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(advice.build(Path(d))["r2"])


if __name__ == "__main__":
    unittest.main()
