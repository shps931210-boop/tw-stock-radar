import json
import tempfile
import time
import unittest
from pathlib import Path

from app import agg_buffer as AB


def rows(n):
    return [{"stock_id": f"S{i}", "ai": {"modes": {"aggressive": {"rank": i + 1}}}} for i in range(n)]


class Promote(unittest.TestCase):
    def test_held_within_k_moves_to_front_by_rank(self):
        out = [r["stock_id"] for r in AB.promote(rows(120), {"S50", "S20", "S100"}, k=90)]
        self.assertEqual(out[:2], ["S20", "S50"])
        self.assertEqual(out.index("S100"), 100)   # 超過前 90 名不續抱，位置不變
        self.assertEqual(len(out), 120)

    def test_no_held_keeps_order(self):
        r = rows(5)
        self.assertEqual(AB.promote(r, set()), r)


class Previous(unittest.TestCase):
    def test_reads_ai_half_of_latest_file_before_date(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            pick = lambda xs: {"rec_picks": {"aggressive": xs}}
            (p / "2026-12-22.json").write_text(json.dumps(pick([{"stock_id": "OLD", "mix_from": "ai"}])))
            (p / "2026-12-23.json").write_text(json.dumps(pick([{"stock_id": "A", "mix_from": "ai"}, {"stock_id": "R", "mix_from": "r2"}])))
            time.sleep(0.01)
            (p / "2026-12-23.v2.json").write_text(json.dumps(pick([{"stock_id": "B", "mix_from": "both"}, {"stock_id": "R", "mix_from": "r2"}])))
            (p / "2026-12-24.json").write_text(json.dumps(pick([{"stock_id": "TODAY", "mix_from": "ai"}])))
            self.assertEqual(AB.previous_ai("2026-12-24", p), {"B"})

    def test_old_files_without_mix_from_use_top_n(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "2026-12-01.json").write_text(json.dumps({"rec_picks": {"aggressive": [{"stock_id": f"S{i}"} for i in range(15)]}}))
            self.assertEqual(AB.previous_ai("2026-12-02", p), {f"S{i}" for i in range(10)})


if __name__ == "__main__":
    unittest.main()
