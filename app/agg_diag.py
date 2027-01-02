"""積極型 2025 年起輸 0050 的差距拆解（2026-12-25，分析，不改規則）。執行：SECTOR_CACHE=1 python -m app.agg_diag"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config
from . import norm_study as NS
from . import pit_backtest as pb
from . import sector_study as S
from .aggs13_study import lists
from .aggsurp_study import blend
from .r2s3_study import surge3
from .secsurp_study import surprise_at
from .turn_study import comb, eq

OUT = config.ROOT / "history" / "backtest" / "agg_diag.json"


def norm(w, r):
    got = {s: x for s, x in w.items() if pd.notna(r.get(s))}
    t = sum(got.values())
    return {s: x / t for s, x in got.items()} if t else {}


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    D = A.load("stocks.db")
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    dates = list(D["dates"])
    rows, ind_rows, size_rows, names = [], [], [], {}
    for p in P:
        if p["signal"] < NS.HOLDOUT_FROM:
            continue
        f, r = p["f"], p["f"]["ret"]
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        ai = norm(eq(blend(f, surprise_at(S1, p["signal"]), 30)), r)
        s13 = norm(eq(lists(D, S1, S3, ok[-1], i)[1]) if ok else {}, r)
        w = norm(comb([(0.5, ai), (0.5, s13)]), r)
        cap = pd.to_numeric(f["cap"], errors="coerce").dropna()
        cap = cap[r.reindex(cap.index).notna()]
        top50 = cap.sort_values(ascending=False).index[:50]
        bw = (cap[top50] / cap[top50].sum()).to_dict()          # 0050 代理：市值前 50 大市值加權
        crank = cap.rank(ascending=False)
        g = lambda ww: float(sum(x * r[s] for s, x in ww.items()))
        tsmc = float(r.get("2330", np.nan))
        rows.append({"signal": p["signal"], "bench": float(p["bench"]), "proxy": g(bw), "port": g(w), "ai": g(ai), "s13": g(s13),
                     "tsmc": tsmc, "tsmc_w_proxy": round(bw.get("2330", 0.0), 3), "tsmc_w_port": round(w.get("2330", 0.0), 3)})
        for s, x in w.items():
            names.setdefault(s, 0.0)
            names[s] += x * (r[s] - p["bench"])
        for side, ww in (("port", w), ("proxy", bw)):
            for s, x in ww.items():
                ind_rows.append({"signal": p["signal"], "side": side, "ind": f.loc[s, "industry"], "w": x, "c": x * r[s]})
                k = crank.get(s, 9999)
                b = "前50大" if k <= 50 else "51–150" if k <= 150 else "151–300" if k <= 300 else "300名外"
                size_rows.append({"signal": p["signal"], "side": side, "size": b, "w": x, "c": x * r[s]})
    R = pd.DataFrame(rows)
    n = len(R)
    tot = lambda x: round(float(np.prod(1 + x) - 1) * 100, 1)
    summary = {"periods": n, "bench_total": tot(R["bench"]), "proxy_total": tot(R["proxy"]), "port_gross_total": tot(R["port"]),
               "ai_total": tot(R["ai"]), "s13_total": tot(R["s13"]), "tsmc_total": tot(R["tsmc"].fillna(0)),
               "avg_excess_gross": round(float((R["port"] - R["bench"]).mean()) * 100, 2),
               "avg_ai_minus_bench": round(float((R["ai"] - R["bench"]).mean()) * 100, 2),
               "avg_s13_minus_bench": round(float((R["s13"] - R["bench"]).mean()) * 100, 2),
               "avg_tsmc_w_proxy": round(float(R["tsmc_w_proxy"].mean()), 3), "avg_tsmc_w_port": round(float(R["tsmc_w_port"].mean()), 3)}
    I = pd.DataFrame(ind_rows).groupby(["side", "ind"])[["w", "c"]].sum() / n
    ind = (I.unstack(0).fillna(0))
    ind.columns = [f"{a}_{b}" for a, b in ind.columns]
    ind["c_gap"] = ind["c_port"] - ind["c_proxy"]
    ind = ind.sort_values("c_gap")
    Z = pd.DataFrame(size_rows).groupby(["side", "size"])[["w", "c"]].sum() / n
    size = Z.unstack(0).fillna(0)
    size.columns = [f"{a}_{b}" for a, b in size.columns]
    size["c_gap"] = size["c_port"] - size["c_proxy"]
    R["gap"] = R["port"] - R["bench"]
    nm = pd.Series(names).sort_values()
    return {"generated_at": config.now().isoformat(timespec="seconds"), "summary": summary,
            "periods": R.round(4).to_dict("records"),
            "industry_per_period_pct": (ind * 100).round(2).reset_index().to_dict("records"),
            "size_per_period_pct": (size * 100).round(2).reset_index().to_dict("records"),
            "worst_names_sum_excess_pct": (nm.head(10) * 100).round(1).to_dict(), "best_names_sum_excess_pct": (nm.tail(10) * 100).round(1).to_dict()}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(r["summary"], ensure_ascii=False))
    print(pd.DataFrame(r["periods"])[["signal", "bench", "proxy", "port", "ai", "s13", "tsmc", "tsmc_w_proxy"]].to_string())
    print(pd.DataFrame(r["industry_per_period_pct"]).to_string())
    print(pd.DataFrame(r["size_per_period_pct"]).to_string())
    print(r["worst_names_sum_excess_pct"]); print(r["best_names_sum_excess_pct"])
