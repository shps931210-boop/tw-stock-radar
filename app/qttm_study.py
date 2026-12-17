"""季報近四季獲利驚喜（2026-12-07 事前登記：docs/prereg_qttm_1207.md）。執行：python -m app.qttm_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config
from . import pit_backtest as pb

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "qttm.json"


def ttm_table(fin: pd.DataFrame) -> pd.DataFrame:
    F = fin.pivot_table(index="period", columns="stock_id", values="eps", aggfunc="last").astype(float).sort_index()
    T = F.rolling(4, min_periods=4).sum()
    d = T - T.shift(4)
    hist = pd.concat([d.shift(k) for k in range(1, 9)], keys=range(8))
    cnt = hist.groupby(level=1).count()
    sd = hist.groupby(level=1).std(ddof=1)
    return (d / sd).where((cnt >= 6) & (sd > 0))


def run(dbname: str = "stocks.db") -> dict:
    D = A.load(dbname)
    Q, T = A.sue_table(D["fin"]), ttm_table(D["fin"])
    dates, rows = D["dates"], []
    for per in Q.index:
        av = pb.fin_available(per)
        if av < A.START:
            continue
        i = A._first_on_or_after(dates, av)
        if i is None or i + 1 + A.HOLD >= len(dates):
            continue
        pre = A._first_on_or_after(dates, str((pd.Timestamp(av) - pd.Timedelta(days=45)).date())) - 1
        U = A.universe(D, i)
        react = (D["C"].iloc[i] / D["C"].iloc[pre] - 1) - (D["bc"].iloc[i] / D["bc"].iloc[pre] - 1)
        s1 = Q.loc[per].reindex(U).dropna()
        st = T.loc[per].reindex(U).dropna() if per in T.index else pd.Series(dtype=float)
        both = pd.DataFrame({"a": s1, "b": st}).dropna()
        both = both[(both["a"] > 0) & (both["b"] > 0)]
        L = {"Q1": list(A._combo(pd.DataFrame({"s": s1, "r": react.reindex(s1.index)}).dropna()).index[:A.N]),
             "QT": list(A._combo(pd.DataFrame({"s": st, "r": react.reindex(st.index)}).dropna()).index[:A.N]),
             "Q14": list(A._combo(pd.DataFrame({"s": (both["a"].rank(pct=True) + both["b"].rank(pct=True)) / 2,
                                                "r": react.reindex(both.index)}).dropna()).index[:A.N])}
        H = {k: A.hold(D, v, i + 1, i + 1 + A.HOLD) for k, v in L.items()}
        if any(h.get("excess") is None for h in H.values()):
            continue
        rows.append({"period": per, "signal": dates[i], **{k: H[k]["excess"] for k in H}, **{f"{k}_big": H[k]["big_loss"] for k in H}})
    dev = np.array([r["signal"] < A.HOLDOUT_FROM for r in rows])
    h = int(dev.sum()) // 2
    res = {}
    for key in ("Q1", "QT", "Q14"):
        ex = np.array([r[key] for r in rows], float)
        d, t = ex[dev], A._t(ex[dev])
        v = {"dev": A._r(d.mean() * 100), "t": A._r(t), "halves": [A._r(d[:h].mean() * 100), A._r(d[h:].mean() * 100)],
             "beat_share": A._r((d > 0).mean() * 100, 1), "holdout": A._r(ex[~dev].mean() * 100), "n_holdout": int((~dev).sum()),
             "worst": A._r(ex.min() * 100), "big_loss_pct": A._r(np.mean([r[f"{key}_big"] for r in rows]) * 100, 1)}
        v["passed"] = bool(t is not None and t >= T_NEED and d.mean() > 0 and d[:h].mean() > 0 and d[h:].mean() > 0
                           and (d > 0).mean() > 0.5 and ex[~dev].mean() > 0)
        if key != "Q1":
            df = ex - np.array([r["Q1"] for r in rows])
            td = A._t(df[dev])
            v["vs_q1"] = {"dev": A._r(df[dev].mean() * 100), "t": A._r(td), "halves": [A._r(df[dev][:h].mean() * 100), A._r(df[dev][h:].mean() * 100)],
                          "holdout": A._r(df[~dev].mean() * 100)}
            v["better"] = bool(td is not None and td >= T_NEED and df[dev][:h].mean() > 0 and df[dev][h:].mean() > 0 and df[~dev].mean() > 0)
        res[key] = v
    out = {"schema_version": 1, "prereg": "docs/prereg_qttm_1207.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": dates[-1], "t_need": T_NEED, "events_n": len(rows), "results": res}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    r = run()
    print(r["events_n"])
    for k, v in r["results"].items():
        print(k, v)
