"""月營收年增由負轉正名單（2026-12-19 事前登記：docs/prereg_turn_1219.md）。執行：SECTOR_CACHE=1 python -m app.turn_study"""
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

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "turn.json"


def eq(xs):
    return {s: 1 / len(xs) for s in xs} if xs else {}


def yoy_table(rev: pd.DataFrame) -> pd.DataFrame:
    R = rev.pivot_table(index="ym", columns="stock_id", values="revenue", aggfunc="last")
    R.index = pd.PeriodIndex(R.index, freq="M")
    R = R.reindex(pd.period_range(R.index.min(), R.index.max(), freq="M")).astype(float)
    return (R / R.shift(12) - 1).where(R.shift(12) > 0)


def tp_list(D, Y, ym, i):
    if ym not in Y.index or (ym - 3) not in Y.index:
        return []
    y0, y1, y2, y3 = (Y.loc[ym - k] for k in range(4))
    turn = (y0 > 0) & (y1 < 0) & (y2 < 0) & (y3 < 0)
    U = A.universe(D, i)
    ids = [s for s in U if bool(turn.get(s, False))]
    if not ids:
        return []
    dates = D["dates"]
    pre = A._first_on_or_after(dates, f"{(ym + 1).year}-{(ym + 1).month:02d}-01") - 1
    react = (D["C"].iloc[i] / D["C"].iloc[pre] - 1) - (D["bc"].iloc[i] / D["bc"].iloc[pre] - 1)
    g = pd.DataFrame({"s": y0.reindex(ids), "r": react.reindex(ids)}).dropna()
    return list(A._combo(g).index[:A.N])


def comb(parts):
    out, live = {}, [(w, x) for w, x in parts if x]
    tw = sum(w for w, _ in live)
    for w, x in live:
        for s, v in x.items():
            out[s] = out.get(s, 0) + w / tw * v
    return out


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    D = A.load("stocks.db")
    S1, S3, Y = A.surge_table(D["rev"]), surge3(D["rev"]), yoy_table(D["rev"])
    dates = list(D["dates"])
    ai = [eq(blend(p["f"], surprise_at(S1, p["signal"]), 30)) for p in P]
    s13, tp = [], []
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        s13.append(eq(lists(D, S1, S3, ok[-1], i)[1]) if ok else {})
        tp.append(eq(tp_list(D, Y, ok[-1], i)) if ok else {})
    log(f"TP 平均 {np.mean([len(x) for x in tp]):.1f} 檔，空的期數 {sum(1 for x in tp if not x)}；和 S13 平均重疊 {np.mean([len(set(a) & set(b)) for a, b in zip(tp, s13)]):.2f}")
    W = {"base": [comb([(0.5, a), (0.5, b)]) for a, b in zip(ai, s13)],
         "TP": [x or {} for x in tp],
         "AT": [comb([(0.5, a), (0.25, b), (0.25, c)]) for a, b, c in zip(ai, s13, tp)]}
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, R["base"] if k == "AT" else None), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(W[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_turn_1219.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in ("TP",) if (res[k]["dev"].get("t_excess") or 0) >= T_NEED and min(res[k]["halves"]) > 0
                       and res[k]["holdout"]["avg_excess"] > 0], "improves": [k for k in ("AT",) if res[k]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"), x["dev"].get("t_excess"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
