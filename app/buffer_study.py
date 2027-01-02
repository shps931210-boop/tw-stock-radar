"""產業名單換股緩衝（2026-12-06 事前登記：docs/prereg_buffer_1206.md）。

SB 的每個產業：上一期持有、這期產業內候選排名 ≤ 2k 的先續抱，剩下名額照排名補。
執行：SECTOR_CACHE=1 python -m app.buffer_study
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from . import norm_study as NS
from . import sector_study as S

T_NEED = 2.3
MODES = {"stable": "穩健型", "balanced": "均衡型"}
OUT = config.ROOT / "history" / "backtest" / "buffer.json"
BUF = 2


def portfolio(f: pd.DataFrame, mode: str, prev: set[str]) -> dict:
    cap = pd.to_numeric(f["cap"], errors="coerce")
    big = cap.dropna().sort_values(ascending=False).index[:S.BIG]
    wi = cap[big].groupby(f.loc[big, "industry"]).sum()
    wi = wi / wi.sum()
    k = (wi * S.N).round().astype(int)
    k = k[k > 0]
    wi = wi[k.index] / wi[k.index].sum()
    rk = pd.to_numeric(f[f"rk_{mode}"], errors="coerce")
    ok = rk.notna() & (pd.to_numeric(f["close"], errors="coerce") >= 10) & (pd.to_numeric(f["val"], errors="coerce") >= 5e7)
    ok &= f.index.isin(cap.dropna().sort_values(ascending=False).index[:S.LARGE])
    out = {}
    for ind, n in k.items():
        cand = list(rk[ok & (f["industry"] == ind)].sort_values().index)
        keep = [s for s in cand[: BUF * n] if s in prev][:n]
        c = keep + [s for s in cand if s not in keep][: n - len(keep)]
        for s in c:
            out[s] = wi[ind] / len(c)
    t = sum(out.values())
    return {s: x / t for s, x in out.items()} if t else {}


def turnover(W) -> float:
    t = [sum(max(0.0, x - a.get(s, 0.0)) for s, x in b.items()) for a, b in zip(W[:-1], W[1:])]
    return round(float(np.mean(t)) * 100, 1)


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    res = {}
    for m, name in MODES.items():
        WB = [S.portfolio(p["f"], m, "SB") for p in P]
        WU, prev = [], set()
        for p in P:
            w = portfolio(p["f"], m, prev)
            WU.append(w)
            prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
        rb, ru = S.net(P, WB), S.net(P, WU)
        res[m] = {"name": name}
        for k, r, W, base in (("SB", rb, WB, None), ("BUF", ru, WU, rb)):
            res[m][k] = {**NS.stats(Q, r, base), "mdd": S.mdd(r), "turnover": turnover(W),
                         "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                         "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
        res[m]["last"] = {s: round(x * 100, 1) for s, x in WU[-1].items()}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_buffer_1206.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "results": res,
            "passed": [f"BUF_{m}" for m in MODES if res[m]["BUF"]["passed"]],
            "improves": [f"BUF_{m}" for m in MODES if res[m]["BUF"]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for m, v in r["results"].items():
        for k in ("SB", "BUF"):
            x = v[k]
            print(m, k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"],
                  "vs", x.get("vs_base"), "mdd", x["mdd"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"],
                  x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], "passed", r["passed"], "improves", r["improves"])
