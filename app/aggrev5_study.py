"""積極型 AI 名單剔除近 5 日急漲股（2026-12-25 事前登記：docs/prereg_aggrev5_1225.md）。執行：SECTOR_CACHE=1 python -m app.aggrev5_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import buffer_study as B
from . import config
from . import norm_study as NS
from . import pit_backtest as pb
from . import sector_study as S
from .aggs13_study import lists
from .aggsurp_study import blend
from .r2s3_study import surge3
from .secsurp_study import surprise_at
from .turn_study import comb, eq

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "aggrev5.json"


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    D = A.load("stocks.db")
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    dates = list(D["dates"])
    R5 = D["C"] / D["C"].shift(5) - 1
    base, ve, dve = [], [], []

    def pick(f0, su, keep_fn):
        f = f0.copy()
        rk = pd.to_numeric(f["rk_aggressive"], errors="coerce")
        top = list(rk.dropna().sort_values().index[:30])
        keep = [s for s in top if keep_fn(s)]
        f.loc[~f.index.isin(keep), "rk_aggressive"] = np.nan
        return eq(blend(f, su, 30)), 30 - len(keep)
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        s13 = eq(lists(D, S1, S3, ok[-1], i)[1]) if ok else {}
        su = surprise_at(S1, p["signal"])
        base.append(comb([(0.5, eq(blend(p["f"], su, 30))), (0.5, s13)]))
        pr = R5.iloc[i].reindex(p["f"].index).dropna().rank(pct=True)
        hot = set(pr.index[pr >= 0.9])
        a, n1 = pick(p["f"], su, lambda s: s not in hot)
        ve.append(comb([(0.5, a), (0.5, s13)]))
        dve.append(n1)
    log(f"前 30 名平均拿掉 {np.mean(dve):.1f} 檔")
    W = {"base": base, "SR90": ve}
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k == "base" else R["base"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(W[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_aggrev5_1225.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "avg_dropped": round(float(np.mean(dve)), 1), "t_need": T_NEED,
            "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in ("SR90",) if res[k].get("passed")], "improves": [k for k in ("SR90",) if res[k].get("improves")]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
