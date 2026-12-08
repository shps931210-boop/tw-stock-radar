"""積極型：前 30 名內用「AI 分數＋營收驚喜」重新排序（2026-12-08 研究 aggsurp AS30，使用者同意後上線）。

研究：docs/prereg_aggsurp_1208.md、docs/result_aggsurp_1208.md。2025 起回測 +13.2% → +28.1%（不顯著，使用者決定採用）。
- 營收驚喜＝announce_study.surge_table（MSURGE），只用當天已可使用的月份（隔月 11 日起，pit_backtest.rev_available）。
- 只改積極型前 TOP 名的先後順序；原始分數與名次（ai.modes）不動。之後的高波動剔除、同產業最多 2 檔照舊。
"""
from __future__ import annotations

import pandas as pd

from . import db

MODES = ("aggressive",)
TOP = 30


def latest(dbname: str, today: str) -> tuple[str | None, dict]:
    """回傳 (使用的營收月份, {股票代號: 驚喜值})。"""
    from . import announce_study as A   # 延後載入，避免 pit_backtest → snapshot → liquidity 的循環匯入
    from . import pit_backtest as pb
    with db.connect(dbname) as con:
        rev = db.read(con, "SELECT stock_id, ym, revenue FROM revenue")
    if rev.empty:
        return None, {}
    S = A.surge_table(rev)
    ok = [p for p in S.index if pb.rev_available(str(p)) <= today]
    if not ok:
        return None, {}
    s = S.loc[ok[-1]].dropna()
    return str(ok[-1]), {str(k): float(v) for k, v in s.items()}


def reorder(ranked: list[dict], surp: dict, top: int = TOP) -> list[dict]:
    """ranked：依原始名次排好。前 top 名改用「名次百分位＋驚喜百分位」平均排序（沒有驚喜資料當 0.5），其餘不動。"""
    head, rest = ranked[:top], ranked[top:]
    if not head or not surp:
        return ranked
    ids = [r["stock_id"] for r in head]
    a = pd.Series(range(len(ids), 0, -1), index=ids, dtype=float).rank(pct=True)
    b = pd.Series({i: surp.get(i) for i in ids}, dtype=float).rank(pct=True).fillna(0.5)
    by = {r["stock_id"]: r for r in head}
    order = ((a + b) / 2).sort_values(ascending=False, kind="stable").index
    return [by[i] for i in order] + rest
