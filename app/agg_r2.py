"""積極型：一半原本名單＋一半月營收驚喜名單 R2（2026-12-15 使用者選「改」；研究：docs/result_aggr2_1215.md，候選 AR50）。

- 原本名單＝積極型推薦前 10 名（AS30 排序、高波動剔除、同產業最多 2 檔之後），各 5%。
- R2 名單＝history/predictions/announce/current.json（最近一次營收公告後的 R2 10 檔），各 5%；兩邊都有的相加。
  2026-12-17 起改用同一檔的 s13（單月與近三個月營收驚喜都 > 0＋公告期強勢，docs/result_aggs13_1217.md，使用者選「改」）。
- 推薦名次依合併後比重排序；原始分數與名次（ai.modes）不動。R2 名單超過 45 天沒更新就不用（只用原本名單）。
- 研究是月底訊號日重算 R2；上線用每月 11 日起的 R2 名單（R2 本來的時間點），這是已知差異。
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from . import config

MODE = "aggressive"
N, HALF = 10, 0.5
MAX_AGE = 45
CURRENT = config.ROOT / "history" / "predictions" / "announce" / "current.json"


def r2_list(path: Path = CURRENT, today: str | None = None) -> tuple[str | None, list[str]]:
    try:
        d = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None, []
    sig = d.get("signal_date")
    today = today or config.today().isoformat()
    if not sig or (date.fromisoformat(today) - date.fromisoformat(sig)).days > MAX_AGE:
        return sig, []
    if d.get("s13") is not None:   # 2026-12-17 使用者選「改」：改用 S13（單月＋近三個月營收驚喜），舊檔沒有 s13 才用 R2
        return sig, [str(x) for x in d["s13"]][:N]
    return sig, [str(p["stock_id"]) for p in d.get("picks") or []][:N]


def apply(rows: list[dict], r2: list[str], sig: str | None = None) -> dict:
    by = {r["stock_id"]: r for r in rows}
    rec = lambda s: ((by[s].get("ai") or {}).get("rec") or {}).get(MODE) or {}
    top = sorted((s for s in by if (rec(s).get("rank") or 10 ** 9) <= N and rec(s).get("recommendation_eligibility") == "normal"),
                 key=lambda s: rec(s)["rank"])[:N]
    # 2026-12-16 和正式名單同一道流動性關卡：E／F／不明不放進建議（買不到或買了賣不掉）
    thin = [s for s in r2 if s in by and by[s].get("liquidity_grade") in ("E", "F", "?")]
    r2 = [s for s in r2 if s in by and not by[s].get("disposition") and s not in thin]
    if not top or not r2:
        return {"used": False, "signal_date": sig, "r2": r2, "thin_dropped": thin}
    w = {}
    for s in top:
        w[s] = w.get(s, 0) + HALF / len(top)
    for s in r2:
        w[s] = w.get(s, 0) + (1 - HALF) / len(r2)
    src = {s: ("both" if s in top and s in r2 else "ai" if s in top else "r2") for s in w}
    old = {s: rec(s).get("rank") or 10 ** 9 for s in w}
    head = sorted(w, key=lambda s: (-w[s], old[s]))
    rest = sorted((s for s in by if rec(s).get("rank") and s not in w), key=lambda s: rec(s)["rank"])
    for i, s in enumerate(head, 1):
        x = by[s].setdefault("ai", {}).setdefault("rec", {}).setdefault(MODE, {})
        x.update(rank=i, recommendation_eligibility="normal", recommendation_cap_reason=None, weight=round(w[s] * 100, 1), mix_from=src[s])
    for i, s in enumerate(rest, len(head) + 1):
        by[s]["ai"]["rec"][MODE]["rank"] = i
    return {"used": True, "signal_date": sig, "rule": "積極型：一半原本名單、一半營收驚喜名單 R2（docs/result_aggr2_1215.md）",
            "weights": {s: round(w[s] * 100, 1) for s in head}, "source": src, "thin_dropped": thin}
