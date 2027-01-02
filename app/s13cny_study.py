"""S13 在一、二月營收改看三個月合計（2026-12-26 事前登記：docs/prereg_s13cny_1226.md）。執行：SECTOR_CACHE=1 python -m app.s13cny_study"""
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
from .aggbuf_study import buffered
from .aggs13_study import lists
from .r2s3_study import surge3
from .secsurp_study import surprise_at
from .turn_study import comb, eq

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "s13cny.json"


def s3_list(D, S3, ym, i):
    dates = D["dates"]
    pre = A._first_on_or_after(dates, f"{(ym + 1).year}-{(ym + 1).month:02d}-01") - 1
    U = A.universe(D, i)
    react = (D["C"].iloc[i] / D["C"].iloc[pre] - 1) - (D["bc"].iloc[i] / D["bc"].iloc[pre] - 1)
    s3 = S3.loc[ym].reindex(U).dropna() if ym in S3.index else pd.Series(dtype=float)
    g = pd.DataFrame({"s": s3, "r": react.reindex(s3.index)}).dropna()
    return list(A._combo(g).index[:A.N])


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    D = A.load("stocks.db")
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    dates = list(D["dates"])
    W = {"base": [], "CNY": []}
    prev, nchg = [], 0
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        x = buffered(p["f"], surprise_at(S1, p["signal"]), prev, 90)
        prev = [s for s in x if pd.notna(p["f"]["ret"].get(s))]
        a = lists(D, S1, S3, ok[-1], i)[1] if ok else []
        b = s3_list(D, S3, ok[-1], i) if ok and ok[-1].month in (1, 2) else a
        nchg += b is not a
        W["base"].append(comb([(0.5, eq(x)), (0.5, eq(a))]))
        W["CNY"].append(comb([(0.5, eq(x)), (0.5, eq(b))]))
    log(f"改用 S3 的期數：{nchg}")
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k == "base" else R["base"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(W[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "dev_total": round(float(np.prod(1 + np.array(r)[dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_s13cny_1226.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "changed_periods": nchg, "t_need": T_NEED,
            "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_dev_total": round(float(np.prod(1 + b[dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": ["CNY"] if res["CNY"].get("passed") else [], "improves": ["CNY"] if res["CNY"].get("improves") else []}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "dev_tot", x["dev_total"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("improves"))
    print("bench", r["bench_dev_total"], r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
