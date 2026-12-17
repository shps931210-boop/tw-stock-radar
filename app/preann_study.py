"""月營收公告前先抓潛力股（2026-12-06 事前登記：docs/prereg_preann_1206.md）。執行：python -m app.preann_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config
from . import pit_backtest as pb
from .r2ind_study import ranked

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "preann.json"


def stats(ex, dev):
    h = int(dev.sum()) // 2
    d, t = ex[dev], A._t(ex[dev])
    v = {"dev": A._r(d.mean() * 100), "t": A._r(t), "halves": [A._r(d[:h].mean() * 100), A._r(d[h:].mean() * 100)],
         "beat_share": A._r((d > 0).mean() * 100, 1), "holdout": A._r(ex[~dev].mean() * 100), "worst": A._r(ex.min() * 100)}
    v["passed"] = bool(t is not None and t >= T_NEED and d.mean() > 0 and d[:h].mean() > 0 and d[h:].mean() > 0
                       and (d > 0).mean() > 0.5 and ex[~dev].mean() > 0)
    return v


def run(dbname: str = "stocks.db") -> dict:
    D = A.load(dbname)
    S = A.surge_table(D["rev"])
    dates = D["dates"]
    months = [p for p in S.index if pb.rev_available(str(p)) >= A.START]
    sig = [A._first_on_or_after(dates, pb.rev_available(str(p))) for p in months]
    rows = []
    for k, (ym, i) in enumerate(zip(months, sig)):
        nxt = sig[k + 1] if k + 1 < len(sig) else None
        if i is None or nxt is None or nxt + 1 >= len(dates) or (ym - 1) not in S.index:
            continue
        pre = A._first_on_or_after(dates, f"{(ym + 1).year}-{(ym + 1).month:02d}-01") - 1
        if pre - 20 < 0 or pre + 1 >= i + 1:
            continue
        U = A.universe(D, pre)
        s = S.loc[ym - 1].reindex(U).dropna()
        r = (D["C"].iloc[pre] / D["C"].iloc[pre - 20] - 1).reindex(s.index) - (D["bc"].iloc[pre] / D["bc"].iloc[pre - 20] - 1)
        picks = list(A._combo(pd.DataFrame({"s": s, "r": r}).dropna()).index[:A.N])
        if not picks:
            continue
        p1, p2 = A.hold(D, picks, pre + 1, i + 1), A.hold(D, picks, pre + 1, nxt + 1)
        if p1.get("excess") is None or p2.get("excess") is None:
            continue
        r2 = ranked(D, S, ym, i)[:A.N]
        rows.append({"signal": dates[pre], "PA1": p1["excess"], "PA2": p2["excess"], "hit_r2": len(set(picks) & set(r2)),
                     "days1": i - pre})
    dev = np.array([x["signal"] < A.HOLDOUT_FROM for x in rows])
    res = {k: stats(np.array([x[k] for x in rows], float), dev) for k in ("PA1", "PA2")}
    out = {"schema_version": 1, "prereg": "docs/prereg_preann_1206.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": dates[-1], "t_need": T_NEED, "months_n": len(rows), "avg_hit_r2": A._r(np.mean([x["hit_r2"] for x in rows]), 2),
           "avg_days_to_r2_entry": A._r(np.mean([x["days1"] for x in rows]), 1), "results": res}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    r = run()
    print(r["months_n"], "months; hit R2", r["avg_hit_r2"], "/10; days", r["avg_days_to_r2_entry"])
    for k, v in r["results"].items():
        print(k, v)
