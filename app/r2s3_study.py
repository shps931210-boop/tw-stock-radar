"""三個月營收驚喜（2026-12-06 事前登記：docs/prereg_r2s3_1206.md）。執行：python -m app.r2s3_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config
from . import pit_backtest as pb

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "r2s3.json"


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


def run(dbname: str = "stocks.db") -> dict:
    D = A.load(dbname)
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    dates = D["dates"]
    months = [p for p in S1.index if pb.rev_available(str(p)) >= A.START]
    sig = [A._first_on_or_after(dates, pb.rev_available(str(p))) for p in months]
    rows = []
    for k, (ym, i) in enumerate(zip(months, sig)):
        nxt = sig[k + 1] if k + 1 < len(sig) else None
        if i is None or nxt is None or nxt + 1 >= len(dates):
            continue
        pre = A._first_on_or_after(dates, f"{(ym + 1).year}-{(ym + 1).month:02d}-01") - 1
        U = A.universe(D, i)
        react = (D["C"].iloc[i] / D["C"].iloc[pre] - 1) - (D["bc"].iloc[i] / D["bc"].iloc[pre] - 1)
        s1 = S1.loc[ym].reindex(U).dropna() if ym in S1.index else pd.Series(dtype=float)
        s3 = S3.loc[ym].reindex(U).dropna() if ym in S3.index else pd.Series(dtype=float)
        g1 = pd.DataFrame({"s": s1, "r": react.reindex(s1.index)}).dropna()
        g3 = pd.DataFrame({"s": s3, "r": react.reindex(s3.index)}).dropna()
        both = pd.DataFrame({"a": s1, "b": s3}).dropna()
        both = both[(both["a"] > 0) & (both["b"] > 0)]
        g13 = pd.DataFrame({"s": (both["a"].rank(pct=True) + both["b"].rank(pct=True)) / 2, "r": react.reindex(both.index)}).dropna()
        L = {"R2": list(A._combo(g1).index[:A.N]), "S3": list(A._combo(g3).index[:A.N]), "S13": list(A._combo(g13).index[:A.N])}
        H = {key: A.hold(D, v, i + 1, nxt + 1) for key, v in L.items()}
        if any(h.get("excess") is None for h in H.values()):
            continue
        rows.append({"signal": dates[i], **{key: H[key]["excess"] for key in H}, **{f"{key}_big": H[key]["big_loss"] for key in H},
                     "overlap_s3": len(set(L["R2"]) & set(L["S3"]))})
    dev = np.array([r["signal"] < A.HOLDOUT_FROM for r in rows])
    h = int(dev.sum()) // 2
    res = {}
    for key in ("R2", "S3", "S13"):
        ex = np.array([r[key] for r in rows], float)
        d, t = ex[dev], A._t(ex[dev])
        v = {"dev": A._r(d.mean() * 100), "t": A._r(t), "halves": [A._r(d[:h].mean() * 100), A._r(d[h:].mean() * 100)],
             "beat_share": A._r((d > 0).mean() * 100, 1), "holdout": A._r(ex[~dev].mean() * 100), "worst_month": A._r(ex.min() * 100),
             "big_loss_pct": A._r(np.mean([r[f"{key}_big"] for r in rows]) * 100, 1)}
        v["passed"] = bool(t is not None and t >= T_NEED and d.mean() > 0 and d[:h].mean() > 0 and d[h:].mean() > 0
                           and (d > 0).mean() > 0.5 and ex[~dev].mean() > 0)
        if key != "R2":
            df = ex - np.array([r["R2"] for r in rows])
            td = A._t(df[dev])
            v["vs_r2"] = {"dev": A._r(df[dev].mean() * 100), "t": A._r(td), "halves": [A._r(df[dev][:h].mean() * 100), A._r(df[dev][h:].mean() * 100)],
                          "holdout": A._r(df[~dev].mean() * 100)}
            v["better"] = bool(td is not None and td >= T_NEED and df[dev][:h].mean() > 0 and df[dev][h:].mean() > 0 and df[~dev].mean() > 0)
        res[key] = v
    out = {"schema_version": 1, "prereg": "docs/prereg_r2s3_1206.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": dates[-1], "t_need": T_NEED, "months_n": len(rows), "avg_overlap_s3": A._r(np.mean([r["overlap_s3"] for r in rows]), 1), "results": res}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    r = run()
    print(r["months_n"], "overlap", r["avg_overlap_s3"])
    for k, v in r["results"].items():
        print(k, v)
