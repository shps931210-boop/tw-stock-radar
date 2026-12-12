"""R2 加股價營收比（2026-12-08 事前登記：docs/prereg_r2ps_1208.md）。執行：python -m app.r2ps_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config
from . import pit_backtest as pb

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "r2ps.json"


def ttm_revenue(rev: pd.DataFrame, sig: str) -> pd.Series:
    """訊號日已公布的最近 12 個月營收合計（每檔要有完整 12 個月）。"""
    r = rev[rev["ym"].map(pb.rev_available) <= sig]
    out = {}
    for sid, g in r.groupby("stock_id"):
        g = g.sort_values("ym").tail(12)
        if len(g) == 12 and (pd.Period(g["ym"].iloc[-1], "M") - pd.Period(g["ym"].iloc[0], "M")).n == 11:
            out[sid] = float(g["revenue"].sum())
    return pd.Series(out)


def run(dbname: str = "stocks.db") -> dict:
    D = A.load(dbname)
    S = A.surge_table(D["rev"])
    rev = D["rev"].copy()
    rev["ym"] = rev["ym"].astype(str)
    dates = D["dates"]
    months = [p for p in S.index if pb.rev_available(str(p)) >= A.START]
    sig = [A._first_on_or_after(dates, pb.rev_available(str(p))) for p in months]
    rows = []
    for k, (ym, i) in enumerate(zip(months, sig)):
        nxt = sig[k + 1] if k + 1 < len(sig) else None
        if i is None or nxt is None or nxt + 1 >= len(dates):
            continue
        sd = dates[i]
        pre = A._first_on_or_after(dates, f"{(ym + 1).year}-{(ym + 1).month:02d}-01") - 1
        U = A.universe(D, i)
        s = S.loc[ym].reindex(U).dropna() if ym in S.index else pd.Series(dtype=float)
        react = (D["C"].iloc[i] / D["C"].iloc[pre] - 1).reindex(s.index) - (D["bc"].iloc[i] / D["bc"].iloc[pre] - 1)
        mcap = (D["CR"].iloc[i] * A.shares_at(D["fin"], sd)).reindex(U)
        ps = (mcap / ttm_revenue(rev, sd).reindex(U)).replace([np.inf, -np.inf], np.nan)
        ps = ps[ps > 0].dropna()
        med = ps.median()
        g = pd.DataFrame({"s": s, "r": react}).dropna()
        pos = g[(g["s"] > 0) & (g["r"] > 0)].join(ps.rename("ps"), how="inner")
        L = {"R2": list(A._combo(g).index[:A.N]),
             "PV1": list(A._combo(pos[pos["ps"] < med][["s", "r"]]).index[:A.N])}
        if len(pos):
            sc = (pos["s"].rank(pct=True) + pos["r"].rank(pct=True) + (-pos["ps"]).rank(pct=True)) / 3
            L["PV2"] = list(sc.sort_values(ascending=False).index[:A.N])
        else:
            L["PV2"] = []
        H = {key: A.hold(D, v, i + 1, nxt + 1) for key, v in L.items()}
        if any(h.get("excess") is None for h in H.values()):
            continue
        rows.append({"signal": sd, **{key: H[key]["excess"] for key in H}, **{f"{key}_big": H[key]["big_loss"] for key in H},
                     "ps_cov": round(len(pos) / max(1, len(g[(g["s"] > 0) & (g["r"] > 0)])), 2)})
    dev = np.array([r["signal"] < A.HOLDOUT_FROM for r in rows])
    h = int(dev.sum()) // 2
    res = {}
    for key in ("R2", "PV1", "PV2"):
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
    out = {"schema_version": 1, "prereg": "docs/prereg_r2ps_1208.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": dates[-1], "t_need": T_NEED, "months_n": len(rows),
           "ps_coverage": A._r(np.mean([r["ps_cov"] for r in rows]) * 100, 1), "results": res}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    r = run()
    print(r["months_n"], "PS coverage", r["ps_coverage"])
    for k, v in r["results"].items():
        print(k, v)
