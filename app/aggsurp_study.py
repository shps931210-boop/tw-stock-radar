"""積極型用營收驚喜幫忙排序（2026-12-08 事前登記：docs/prereg_aggsurp_1208.md）。執行：SECTOR_CACHE=1 python -m app.aggsurp_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config, db
from . import norm_study as NS
from . import sector_study as S
from .aggind_study import pick
from .secsurp_study import surprise_at

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "aggsurp.json"
TOPS = {"AS50": 50, "AS30": 30}


def blend(f, su, top, cap=2, n=10):
    rk = pd.to_numeric(f["rk_aggressive"], errors="coerce").dropna().sort_values()
    idx = rk.index[:top]
    a = (-rk[idx]).rank(pct=True)
    b = su.reindex(idx).rank(pct=True).fillna(0.5)
    order = ((a + b) / 2).sort_values(ascending=False, kind="stable").index
    out, cnt = [], {}
    for s in order:
        ind = f.loc[s, "industry"]
        if cnt.get(ind, 0) >= cap:
            continue
        out.append(s)
        cnt[ind] = cnt.get(ind, 0) + 1
        if len(out) == n:
            break
    return out


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        rev = db.read(con, "SELECT stock_id, ym, revenue FROM revenue")
    Sg = A.surge_table(rev)
    SU = [surprise_at(Sg, p["signal"]) for p in P]
    NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    L = {"C2": [pick(p["f"], 2) for p in P], **{k: [blend(p["f"], su, t) for p, su in zip(P, SU)] for k, t in TOPS.items()}}
    R = {k: NS.net(Q, v) for k, v in L.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k == "C2" else R["C2"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1),
                  "changed": round(float(np.mean([len(set(a) - set(b)) for a, b in zip(L[k], L["C2"])])), 2)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_aggsurp_1208.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in TOPS if res[k]["passed"]], "improves": [k for k in TOPS if res[k]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "ho_tot", x["holdout_total"], "tot", x["full_total"], "chg", x["changed"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
