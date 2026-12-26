"""積極型 AI 半續抱緩衝（2026-12-25 事前登記：docs/prereg_aggbuf_1225.md）。執行：SECTOR_CACHE=1 python -m app.aggbuf_study"""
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
OUT = config.ROOT / "history" / "backtest" / "aggbuf.json"


def buffered(f, su, prev: list, k: int, cap=2, n=10) -> list:
    rk = pd.to_numeric(f["rk_aggressive"], errors="coerce").dropna().sort_values()
    pos = {s: j + 1 for j, s in enumerate(rk.index)}
    out, cnt = [], {}

    def add(s):
        ind = f.loc[s, "industry"]
        if s in out or cnt.get(ind, 0) >= cap or len(out) >= n:
            return
        out.append(s)
        cnt[ind] = cnt.get(ind, 0) + 1
    for s in sorted([s for s in prev if pos.get(s, 10 ** 9) <= k], key=lambda s: pos[s]):
        add(s)
    for s in blend(f, su, 30, cap=10 ** 6, n=30):
        add(s)
    return out


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    D = A.load("stocks.db")
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    dates = list(D["dates"])
    W = {"base": [], "BK60": [], "BK90": []}
    AI = {"base": [], "BK60": [], "BK90": []}
    prev = {"BK60": [], "BK90": []}
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        s13 = eq(lists(D, S1, S3, ok[-1], i)[1]) if ok else {}
        su = surprise_at(S1, p["signal"])
        a = blend(p["f"], su, 30)
        W["base"].append(comb([(0.5, eq(a)), (0.5, s13)])); AI["base"].append(eq(a))
        for key, k in (("BK60", 60), ("BK90", 90)):
            x = buffered(p["f"], su, prev[key], k)
            W[key].append(comb([(0.5, eq(x)), (0.5, s13)])); AI[key].append(eq(x))
            prev[key] = [s for s in x if pd.notna(p["f"]["ret"].get(s))]
    log("AI 半換手：" + "、".join(f"{k} {B.turnover(v)}" for k, v in AI.items()))
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k == "base" else R["base"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(W[k]), "ai_turnover": B.turnover(AI[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "dev_total": round(float(np.prod(1 + np.array(r)[dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_aggbuf_1225.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED,
            "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_dev_total": round(float(np.prod(1 + b[dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in ("BK60", "BK90") if res[k].get("passed")], "improves": [k for k in ("BK60", "BK90") if res[k].get("improves")]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], x["ai_turnover"], "dev_tot", x["dev_total"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("improves"))
    print("bench", r["bench_dev_total"], r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
