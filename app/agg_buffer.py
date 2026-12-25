"""積極型 AI 半續抱緩衝（2026-12-25 研究 aggbuf BK90；docs/prereg_aggbuf_1225.md、docs/result_aggbuf_1225.md）。

- 上一份正式精選裡積極型 AI 半的股票（mix_from 為 ai 或 both），若今天積極型原始名次（ai.modes.aggressive.rank）仍在前 K 名，
  就排到候選最前面（依原始名次先後），其餘照原本順序（AS30 排序）。之後的高波動剔除、同產業最多 2 檔照舊。
- 研究是每期（約一個月）調整一次；上線是每天重算，等於每天檢查一次「還在前 90 名就續抱」，這是已知差異。
- 原始分數與名次（ai.modes）不動。
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config

MODES = ("aggressive",)
K = 90
N = 10
PICKS = config.ROOT / "history" / "picks"


def previous_ai(before: str, picks: Path = PICKS, mode: str = "aggressive") -> set[str]:
    """資料日之前最新一份正式精選裡，積極型 AI 半的股票（同一天多版取最後一版）。舊檔沒有 mix_from 就取前 N 名。"""
    fs = sorted((f for f in picks.glob("*.json") if f.name[:10] < before), key=lambda f: (f.name[:10], f.stat().st_mtime))
    for f in reversed(fs):
        try:
            got = json.loads(f.read_text("utf-8")).get("rec_picks", {}).get(mode) or []
        except (OSError, ValueError):
            continue
        if got:
            if any("mix_from" in x for x in got):
                return {str(x["stock_id"]) for x in got if x.get("mix_from") in ("ai", "both")}
            return {str(x["stock_id"]) for x in got[:N]}
    return set()


def promote(ranked: list[dict], held: set[str], mode: str = "aggressive", k: int = K) -> list[dict]:
    """ranked：目前順序。held 裡原始名次 ≤ k 的股票移到最前面（依原始名次），其餘順序不變。"""
    if not held:
        return ranked
    rank = lambda r: ((r.get("ai") or {}).get("modes") or {}).get(mode, {}).get("rank") or 10 ** 9
    keep = sorted((r for r in ranked if r["stock_id"] in held and rank(r) <= k), key=rank)
    ids = {r["stock_id"] for r in keep}
    return keep + [r for r in ranked if r["stock_id"] not in ids]
