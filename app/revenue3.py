"""三個月營收驚喜（2026-12-06 研究：docs/result_r2s3_1206.md，在 research/daily-1201）。

S3：驚喜改用最近 3 個月營收合計（算法同 R2：年增額減過去 12 個月年增額平均、除以標準差）。
S13：單月驚喜與三個月驚喜都 > 0，分數用兩者百分位平均。其他（公告期強勢、綜合排序、10 檔）同 R2。
兩者歷史回測都通過 0050 門檻（t 2.72、2.97）但沒有比 R2 顯著好，所以只做影子紀錄（announce_shadow），不影響正式選股或網站。
"""
from __future__ import annotations

import pandas as pd

from . import announce_study as A

NAMES = {"S3": "三個月營收超乎預期，公告期間股價強過 0050", "S13": "單月和三個月營收都超乎預期，公告期間股價強過 0050"}
Q_NAMES = {"Q14": "單季和近四季獲利都超乎預期，公告期間股價強過 0050"}   # 2026-12-07 研究：docs/result_qttm_1207.md


def surge3(rev: pd.DataFrame) -> pd.DataFrame:
    R = rev.pivot_table(index="ym", columns="stock_id", values="revenue", aggfunc="last")
    R.index = pd.PeriodIndex(R.index, freq="M")
    R = R.reindex(pd.period_range(R.index.min(), R.index.max(), freq="M")).astype(float)
    R3 = R.rolling(3, min_periods=3).sum()
    ur = R3 - R3.shift(12)
    hist = pd.concat([ur.shift(k) for k in range(1, 13)], keys=range(12))
    cnt = hist.groupby(level=1).count()
    mu, sd = hist.groupby(level=1).mean(), hist.groupby(level=1).std(ddof=1)
    return ((ur - mu) / sd).where((cnt >= 9) & (sd > 0))


def picks(D: dict, ym, i: int, S1: pd.DataFrame | None = None, S3: pd.DataFrame | None = None) -> dict:
    """訊號日（第 i 個交易日）收盤後的 S3、S13 名單；只用當天以前的資料。"""
    S1 = A.surge_table(D["rev"]) if S1 is None else S1
    S3 = surge3(D["rev"]) if S3 is None else S3
    dates = D["dates"]
    pre = A._first_on_or_after(dates, f"{(ym + 1).year}-{(ym + 1).month:02d}-01") - 1
    U = A.universe(D, i)
    react = (D["C"].iloc[i] / D["C"].iloc[pre] - 1) - (D["bc"].iloc[i] / D["bc"].iloc[pre] - 1)
    s1 = S1.loc[ym].reindex(U).dropna() if ym in S1.index else pd.Series(dtype=float)
    s3 = S3.loc[ym].reindex(U).dropna() if ym in S3.index else pd.Series(dtype=float)
    g3 = pd.DataFrame({"s": s3, "r": react.reindex(s3.index)}).dropna()
    both = pd.DataFrame({"a": s1, "b": s3}).dropna()
    both = both[(both["a"] > 0) & (both["b"] > 0)]
    g13 = pd.DataFrame({"s": (both["a"].rank(pct=True) + both["b"].rank(pct=True)) / 2, "r": react.reindex(both.index)}).dropna()
    return {"S3": list(A._combo(g3).index[:A.N]), "S13": list(A._combo(g13).index[:A.N]), "universe": len(U)}


def ttm_table(fin: pd.DataFrame) -> pd.DataFrame:
    """近四季 EPS 合計的年增驚喜（算法同 Q1：除以過去 8 季年增額標準差、至少 6 季）。"""
    F = fin.pivot_table(index="period", columns="stock_id", values="eps", aggfunc="last").astype(float).sort_index()
    T = F.rolling(4, min_periods=4).sum()
    d = T - T.shift(4)
    hist = pd.concat([d.shift(k) for k in range(1, 9)], keys=range(8))
    cnt = hist.groupby(level=1).count()
    sd = hist.groupby(level=1).std(ddof=1)
    return (d / sd).where((cnt >= 6) & (sd > 0))


def q14(D: dict, per: str, i: int) -> dict:
    """Q14：單季與近四季 EPS 驚喜都 > 0，分數用兩者百分位平均，再和公告期強勢綜合排序取 10 檔。"""
    from . import pit_backtest as pb
    Q, T = A.sue_table(D["fin"]), ttm_table(D["fin"])
    dates = D["dates"]
    pre = A._first_on_or_after(dates, str((pd.Timestamp(pb.fin_available(per)) - pd.Timedelta(days=45)).date())) - 1
    U = A.universe(D, i)
    react = (D["C"].iloc[i] / D["C"].iloc[pre] - 1) - (D["bc"].iloc[i] / D["bc"].iloc[pre] - 1)
    s1 = Q.loc[per].reindex(U).dropna() if per in Q.index else pd.Series(dtype=float)
    st = T.loc[per].reindex(U).dropna() if per in T.index else pd.Series(dtype=float)
    both = pd.DataFrame({"a": s1, "b": st}).dropna()
    both = both[(both["a"] > 0) & (both["b"] > 0)]
    g = pd.DataFrame({"s": (both["a"].rank(pct=True) + both["b"].rank(pct=True)) / 2, "r": react.reindex(both.index)}).dropna()
    return {"Q14": list(A._combo(g).index[:A.N]), "universe": len(U)}
