"""產業比重對齊 0050 的選股（2026-12-05 事前登記：docs/prereg_sector_1205.md）。

每期：市值前 50 大代表 0050 → 各產業市值比重；每產業挑該模式分數最高的 round(w×10) 檔，產業內等權。
執行：python -m app.sector_study（快取 data/sector_periods.pkl）。
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import pandas as pd

from . import ai_model, config, snapshot
from . import norm_study as NS
from . import pit_backtest as pb
from . import selection_study as ss

T_NEED = 2.6
NS.T_NEED = T_NEED
MODES = NS.MODES
CACHE = config.ROOT / "data" / "sector_periods.pkl"
OUT = config.ROOT / "history" / "backtest" / "sector.json"
N, BIG, LARGE = 10, 50, 150
_D = _CFG = None


def _period(p):
    sig, entry, exit_ = p
    D = _D
    df = pb.frame_at(D, sig)
    d, _ = snapshot.score_frame(df.copy(), _CFG, date.fromisoformat(sig))
    rows = [{k: snapshot._clean(v) for k, v in r.items()} for r in d.to_dict("records")]
    ai_model.annotate(rows)
    f = pd.DataFrame([{"sid": r["stock_id"], "industry": r.get("industry") or "", "cap": r.get("market_cap"),
                       "close": r.get("close"), "val": r.get("avg_value_20"),
                       **{f"rk_{m}": r["ai"]["modes"][m]["rank"] for m in MODES}} for r in rows]).set_index("sid")
    keep = f[[f"rk_{m}" for m in MODES]].notna().any(axis=1) | f["cap"].rank(ascending=False).le(BIG)
    f = f[keep].copy()
    f["ret"] = [pb.hold_return(D, s, entry, exit_)[0] for s in f.index]
    return {"signal": sig, "entry": entry, "exit": exit_, "bench": pb._bench(D, entry, exit_), "f": f}


def collect(dbname: str, log=print) -> list[dict]:
    global _D, _CFG
    if CACHE.exists() and os.environ.get("SECTOR_CACHE") == "1":
        return pickle.loads(CACHE.read_bytes())
    t0 = time.time()
    _D, _CFG = pb.load(dbname), config.load()
    ps = ss.signal_dates(_D["dates"])
    log(f"資料讀取 {time.time() - t0:.0f} 秒；{len(ps)} 期")
    w = max(1, min(4, os.cpu_count() or 1))
    if w > 1 and sys.platform != "win32":
        import multiprocessing as mp
        with ProcessPoolExecutor(w, mp_context=mp.get_context("fork")) as ex:
            P = list(ex.map(_period, ps))
    else:
        P = [_period(p) for p in ps]
    CACHE.write_bytes(pickle.dumps(P))
    log(f"收集完成 {time.time() - t0:.0f} 秒")
    return P


def portfolio(f: pd.DataFrame, mode: str, variant: str) -> dict:
    """回傳 {股票: 權重}。"""
    cap = pd.to_numeric(f["cap"], errors="coerce")
    big = cap.dropna().sort_values(ascending=False).index[:BIG]
    wi = cap[big].groupby(f.loc[big, "industry"]).sum()
    wi = wi / wi.sum()
    k = (wi * N).round().astype(int)
    k = k[k > 0]
    wi = wi[k.index] / wi[k.index].sum()
    rk = pd.to_numeric(f[f"rk_{mode}"], errors="coerce")
    ok = rk.notna() & (pd.to_numeric(f["close"], errors="coerce") >= 10) & (pd.to_numeric(f["val"], errors="coerce") >= 5e7)
    if variant == "SB":
        ok &= f.index.isin(cap.dropna().sort_values(ascending=False).index[:LARGE])
    out = {}
    for ind, n in k.items():
        c = rk[ok & (f["industry"] == ind)].sort_values().index[:n]
        for s in c:
            out[s] = wi[ind] / len(c)
    t = sum(out.values())
    return {s: x / t for s, x in out.items()} if t else {}


def net(P, W) -> list[float]:
    out, prev = [], {}
    for p, w in zip(P, W):
        r = p["f"]["ret"]
        got = {s: x for s, x in w.items() if pd.notna(r.get(s))}
        tot = sum(got.values())
        if not tot:
            out.append(float(p["bench"]))
            prev = {}
            continue
        got = {s: x / tot for s, x in got.items()}
        turn = sum(max(0.0, x - prev.get(s, 0.0)) for s, x in got.items())
        out.append(float(sum(x * r[s] for s, x in got.items()) - pb.COST * turn))
        prev = got
    return out


def mdd(r):
    v = np.cumprod(1 + np.array(r))
    return round(float((v / np.maximum.accumulate(v) - 1).min() * 100), 1)


def run(dbname: str = "stocks.db", log=print) -> dict:
    P = [p for p in collect(dbname, log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    res = {}
    for m, name in MODES.items():
        base = [list(pd.to_numeric(p["f"][f"rk_{m}"], errors="coerce").dropna().sort_values().index[:N]) for p in P]
        rb = NS.net(Q, base)
        res[m] = {"name": name, "base": {**NS.stats(Q, rb, None), "mdd": mdd(rb)}}
        for v in ("SA", "SB"):
            W = [portfolio(p["f"], m, v) for p in P]
            r = net(P, W)
            res[m][v] = {**NS.stats(Q, r, rb), "mdd": mdd(r), "avg_names": round(float(np.mean([len(w) for w in W])), 1),
                         "tsmc_weight": round(float(np.mean([w.get("2330", 0.0) for w in W])) * 100, 1),
                         "elec_weight": round(float(np.mean([sum(x for s, x in w.items() if any(k in p["f"].loc[s, "industry"] for k in ("電子", "半導體", "電腦", "通信"))) for w, p in zip(W, P)])) * 100, 1)}
    b = [p["bench"] for p in P]
    for m in MODES:   # 總報酬（保留段）給使用者看
        dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
        for k in ("base", "SA", "SB"):
            rr = NS.net(Q, [list(pd.to_numeric(p["f"][f"rk_{m}"], errors="coerce").dropna().sort_values().index[:N]) for p in P]) if k == "base" else net(P, [portfolio(p["f"], m, k) for p in P])
            res[m][k]["holdout_total"] = round(float(np.prod(1 + np.array(rr)[~dev]) - 1) * 100, 1)
            res[m][k]["full_total"] = round(float(np.prod(1 + np.array(rr)) - 1) * 100, 1)
    last = P[-1]
    return {"schema_version": 1, "prereg": "docs/prereg_sector_1205.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "bench_holdout_total": round(float(np.prod(1 + np.array([p["bench"] for p in P if p["signal"] >= NS.HOLDOUT_FROM])) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + np.array([p["bench"] for p in P])) - 1) * 100, 1), "t_need": T_NEED, "bench_mdd": mdd(b), "results": res,
            "passed": [f"{m}_{v}" for m in MODES for v in ("SA", "SB") if res[m][v]["passed"]],
            "improves": [f"{m}_{v}" for m in MODES for v in ("SA", "SB") if res[m][v]["improves"]],
            "last": {"signal": last["signal"], **{f"{m}_{v}": {s: round(x * 100, 1) for s, x in portfolio(last["f"], m, v).items()} for m in MODES for v in ("SA", "SB")}}}


if __name__ == "__main__":
    r = run(sys.argv[1] if len(sys.argv) > 1 else "stocks.db")
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for m, v in r["results"].items():
        print(m, "base dev", v["base"]["dev"]["avg_excess"], "ho", v["base"]["holdout"]["avg_excess"], "mdd", v["base"]["mdd"])
        for k in ("SA", "SB"):
            x = v[k]
            print("  ", k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"],
                  "vs_base", x["vs_base"], "mdd", x["mdd"], "n", x["avg_names"], "tsmc", x["tsmc_weight"], "elec", x["elec_weight"], x["passed"], x["improves"])
    print("bench mdd", r["bench_mdd"], "passed", r["passed"], "improves", r["improves"])
