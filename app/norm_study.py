"""景氣循環獲利正規化，三種模式整體重測（事前登記：docs/prereg_norm_1201.md）→ history/backtest/norm.json。

問題：品質（ROE、ROA、營益率、現金流）和估值（盈餘殖利率、自由現金流殖利率）都用「近四季」獲利。
景氣循環股（航運、鋼鐵、塑化）在高峰或剛過高峰時，近四季獲利遠高於正常水準，看起來又便宜又賺錢，被排到前面，接著獲利下滑、股價大跌。
做法：每檔股票算一個「正規化係數」f＝min(1, 過去 12 季的近四季 EPS 平均 ÷ 現在的近四季 EPS)，
把上面六個獲利相關欄位乘上 f 再評分（獲利正常或正在成長的公司 f＝1，完全不變；只有獲利高於自己平均的公司被打折）。
其他（硬性條件、權重、成長、動能、趨勢）全部不變，三種模式一起重測。期數與成交規則和 app/selection_study.py 相同。

用法：python -m app.norm_study [資料庫檔名]（NORM_CACHE=1 沿用 data/norm_periods.pkl）
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import ai_model, config, snapshot, valuation
from . import pit_backtest as pb
from . import selection_study as ss

STUDY_VERSION = "2026-12-01"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "history" / "backtest" / "norm.json"
CACHE = ROOT / "data" / "norm_periods.pkl"
HOLDOUT_FROM = ss.HOLDOUT_FROM
N = 10
LOOKBACK_Q = 12
MIN_Q = 8
SCALE = ["earnings_yield", "fcf_yield", "roe", "roa", "op_margin", "ocf_to_assets"]
T_NEED = 2.6          # 6 個候選（2 種正規化 × 3 模式）的 Bonferroni（單尾 5%）
MODES = {"stable": "穩健型", "balanced": "均衡型", "aggressive": "積極型"}

_D = _CFG = _TTM = None


def ttm_hist(fin: dict) -> dict:
    out = {}
    for sid, g in fin.items():
        x = valuation.eps_ttm_series(g, True)      # 一律用金融業較晚的期限，避免偷看
        if x:
            out[sid] = ([a for a, _ in x], np.array([b for _, b in x], float))
    return out


def factor(sid: str, day: str, falling_only: bool = False) -> float:
    """正規化係數；資料不足回傳 1（不調整）。現在獲利 > 0 但過去平均 ≤ 0：0（沒有正常獲利可看）。
    falling_only：只在近四季 EPS 比一年前低（獲利已經往下）時才打折，成長中的公司不動。"""
    x = _TTM.get(sid)
    if not x:
        return 1.0
    when, v = x
    i = int(np.searchsorted(when, day, side="right")) - 1
    if i < MIN_Q - 1:
        return 1.0
    cur, past = v[i], v[max(0, i - LOOKBACK_Q + 1):i + 1]
    if len(past) < MIN_Q or cur <= 0:
        return 1.0
    if falling_only and not (i >= 4 and cur < v[i - 4]):
        return 1.0
    avg = float(past.mean())
    return 0.0 if avg <= 0 else min(1.0, avg / cur)


def _ranks(df: pd.DataFrame, sig: str) -> dict:
    d, _ = snapshot.score_frame(df.copy(), _CFG, date.fromisoformat(sig))
    rows = [{k: snapshot._clean(v) for k, v in r.items()} for r in d.to_dict("records")]
    ai_model.annotate(rows)
    return {m: {r["stock_id"]: r["ai"]["modes"][m]["rank"] for r in rows if r["ai"]["modes"][m]["rank"] and r["ai"]["modes"][m]["rank"] <= 30}
            for m in MODES}


def _period(p: tuple[str, str, str]) -> dict:
    sig, entry, exit_ = p
    D = _D
    df = pb.frame_at(D, sig)
    base = _ranks(df, sig)
    out = {}
    for key, fo in (("norm", False), ("normf", True)):
        f = df["stock_id"].map(lambda s: factor(s, sig, fo)).astype(float)
        nd = df.copy()
        for c in SCALE:
            if c in nd:
                nd[c] = pd.to_numeric(nd[c], errors="coerce") * f
        out[key] = _ranks(nd, sig)
    norm, normf = out["norm"], out["normf"]
    f = df["stock_id"].map(lambda s: factor(s, sig)).astype(float)
    ids = set().union(*[set(x) for x in base.values()], *[set(x) for x in norm.values()], *[set(x) for x in normf.values()])
    ret = {s: pb.hold_return(D, s, entry, exit_)[0] for s in ids}
    fac = dict(zip(df["stock_id"], f))
    return {"signal": sig, "entry": entry, "exit": exit_, "bench": pb._bench(D, entry, exit_),
            "base": base, "norm": norm, "normf": normf, "ret": ret, "f": {s: fac.get(s) for s in ids}}


def collect(dbname: str, log=print) -> list[dict]:
    global _D, _CFG, _TTM
    if os.environ.get("NORM_CACHE") == "1" and CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    t0 = time.time()
    _D, _CFG = pb.load(dbname), config.load()
    _TTM = ttm_hist(_D["fin"])
    ps = ss.signal_dates(_D["dates"])
    log(f"資料讀取 {time.time() - t0:.0f} 秒；{len(ps)} 期")
    w = max(1, min(4, os.cpu_count() or 1))
    if w > 1 and sys.platform != "win32":
        import multiprocessing as mp
        with ProcessPoolExecutor(w, mp_context=mp.get_context("fork")) as ex:
            P = list(ex.map(_period, ps))
    else:
        P = [_period(p) for p in ps]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(P))
    return P


def top(rank: dict) -> list[str]:
    return [s for s, _ in sorted(rank.items(), key=lambda x: x[1])][:N]


def net(P: list[dict], picks: list[list[str]]) -> list[float]:
    out, prev = [], set()
    for p, ids in zip(P, picks):
        if not ids:
            out.append(0.0)
            prev = set()
            continue
        r = pd.Series({s: p["ret"].get(s) for s in ids}, dtype=float)
        new = [s for s in ids if s not in prev and pd.notna(r.get(s))]
        out.append(float(r.fillna(0).sum() / len(ids) - pb.COST * len(new) / len(ids)))
        prev = set(ids)
    return out


def stats(P: list[dict], r: list[float], base: list[float] | None) -> dict:
    b = np.array([p["bench"] for p in P], float)
    r = np.array(r, float)
    ex = r - b
    dev = np.array([p["signal"] < HOLDOUT_FROM for p in P])
    idx = np.flatnonzero(dev)
    h1, h2 = idx[: len(idx) // 2], idx[len(idx) // 2:]
    up = b >= 0
    pct = lambda x: round(float(np.mean(x)) * 100, 2) if len(x) else None
    t = ss._t(ex[dev])
    v = {"dev": ss.summary(list(r[dev]), list(b[dev])), "holdout": ss.summary(list(r[~dev]), list(b[~dev])),
         "halves": [pct(ex[h1]), pct(ex[h2])], "dev_up": pct(ex[dev & up]), "dev_down": pct(ex[dev & ~up]),
         "holdout_up": pct(ex[~dev & up]), "holdout_down": pct(ex[~dev & ~up])}
    if base is None:
        return v
    d = r - np.array(base, float)
    td = ss._t(d[dev])
    v["vs_base"] = {"dev": pct(d[dev]), "t": None if td is None else round(td, 2), "halves": [pct(d[h1]), pct(d[h2])], "holdout": pct(d[~dev])}
    v["improves"] = bool(td is not None and td >= T_NEED and d[h1].mean() > 0 and d[h2].mean() > 0 and d[~dev].mean() > 0)
    v["checks"] = {f"開發段平均贏 0050 且 t ≥ {T_NEED}": bool(ex[dev].mean() > 0 and t is not None and t >= T_NEED),
                   "開發段前後兩半都贏 0050": bool(ex[h1].mean() > 0 and ex[h2].mean() > 0),
                   "保留段平均贏 0050": bool(ex[~dev].mean() > 0)}
    v["passed"] = all(v["checks"].values())
    return v


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    P = [p for p in collect(dbname, log) if p["bench"] is not None and np.isfinite(p["bench"])]
    res, rows = {}, {}
    for m, name in MODES.items():
        pb_, pn, pf = ([top(p[k][m]) for p in P] for k in ("base", "norm", "normf"))
        rb, rn, rf = net(P, pb_), net(P, pn), net(P, pf)
        rows[m] = (rb, rn, rf)
        ch = lambda X: round(float(np.mean([len(set(a) - set(b)) for a, b in zip(pb_, X)])), 2)
        res[m] = {"name": name, "base": stats(P, rb, None), "norm": stats(P, rn, rb), "normf": stats(P, rf, rb),
                  "avg_names_changed": {"norm": ch(pn), "normf": ch(pf)}}
    last = P[-1]
    return {"schema_version": 1, "study_version": STUDY_VERSION, "prereg": "docs/prereg_norm_1201.md",
            "generated_at": config.now().isoformat(timespec="seconds"), "holdout_from": HOLDOUT_FROM, "periods": len(P),
            "cost_pct": round(pb.COST * 100, 3), "t_need": T_NEED, "results": res,
            "passed": [f"{m}_{k}" for m in MODES for k in ("norm", "normf") if res[m][k]["passed"]],
            "improves": [f"{m}_{k}" for m in MODES for k in ("norm", "normf") if res[m][k]["improves"]],
            "last": {"signal": last["signal"], **{m: {k: top(last[k][m]) for k in ("base", "norm", "normf")} for m in MODES},
                     "f": {s: round(x, 2) for s, x in last["f"].items() if x is not None and x < 1}},
            "rows": [{"signal": p["signal"], "bench": round(p["bench"] * 100, 2),
                      **{f"{m}_{k}": round(rows[m][j][i] * 100, 2) for m in MODES for j, k in enumerate(("base", "norm", "normf"))}}
                     for i, p in enumerate(P)], "seconds": round(time.time() - t0)}


if __name__ == "__main__":
    r = run(sys.argv[1] if len(sys.argv) > 1 else "stocks.db")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for m, v in r["results"].items():
        print(m, json.dumps(v, ensure_ascii=False)[:1500])
