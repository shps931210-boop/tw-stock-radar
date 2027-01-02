"""R2 進場時機（2026-12-06 事前登記：docs/prereg_r2entry_1206.md）。

同一批 R2 事件、出場日不變；進場前錢放 0050（換倉多扣 0.1%）。
D5／D10：原進場日後第 5／10 個交易日開盤買。PB5：10 天內第一次收盤比訊號日收盤低 5%，隔天開盤買；沒有就第 10 天開盤買。
執行：python -m app.r2entry_study，輸出 history/backtest/r2entry.json。
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import announce_study as A
from . import config

T_NEED = 2.4
SWITCH = 0.001
RULES = ("D5", "D10", "PB5")
OUT = config.ROOT / "history" / "backtest" / "r2entry.json"


def entry_index(D, sid, i_sig, i_in, i_out, rule) -> int:
    if rule is None:
        return i_in
    if rule in ("D5", "D10"):
        return min(i_in + int(rule[1:]), i_out - 1)
    C = D["C"][sid]
    ref = C.iloc[i_sig]
    last = min(i_in + 10, i_out - 1)
    if np.isfinite(ref) and ref > 0:
        for k in range(i_in, last):
            c = C.iloc[k]
            if np.isfinite(c) and c / ref - 1 <= -0.05:
                return k + 1
    return last


def stock_ret(D, sid, i_sig, i_in, i_out, rule):
    j = entry_index(D, sid, i_sig, i_in, i_out, rule)
    O, C, bo = D["O"][sid], D["C"][sid], D["bo"]
    o_in = O.iloc[j]
    if not np.isfinite(o_in) or o_in <= 0:
        return None, None
    pre = 1.0
    if j > i_in:
        b = bo.iloc[j] / bo.iloc[i_in]
        pre = (b if np.isfinite(b) else 1.0) * (1 - SWITCH)
    o_out = O.iloc[i_out] if i_out < len(D["dates"]) else np.nan
    if not np.isfinite(o_out):
        last = C.iloc[j:i_out + 1].dropna()
        o_out = float(last.iloc[-1]) if len(last) else np.nan
    if not np.isfinite(o_out):
        return None, None
    o0 = O.iloc[i_in]
    disc = float(o_in / o0 - 1) if np.isfinite(o0) and o0 > 0 else None
    return float(pre * o_out / o_in - 1 - A.COST), disc


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    E = A.monthly_events(D)
    pos = {d: k for k, d in enumerate(D["dates"])}
    log(f"{len(E)} 個 R2 事件，{time.time() - t0:.0f} 秒")
    rows = []
    for e in E:
        i_in, i_out, i_sig = pos[e["entry"]], pos[e["exit"]], pos[e["signal"]]
        b = D["bo"].iloc[i_out] / D["bo"].iloc[i_in] - 1
        if not np.isfinite(b):
            continue
        row = {"signal": e["signal"], "bench": float(b)}
        for key in ("R2",) + RULES:
            rs = [stock_ret(D, s, i_sig, i_in, i_out, None if key == "R2" else key) for s in e["R2"]["picks"]]
            r = [x for x, _ in rs if x is not None]
            dc = [d for x, d in rs if x is not None and d is not None]
            row[key] = {"excess": float(np.mean(r) - b) if r else None, "disc": float(np.mean(dc)) if dc else None}
        rows.append(row)
    rows = [r for r in rows if all(r[k]["excess"] is not None for k in ("R2",) + RULES)]
    dev = np.array([r["signal"] < A.HOLDOUT_FROM for r in rows])
    base = np.array([r["R2"]["excess"] for r in rows], float)
    res = {}
    for key in ("R2",) + RULES:
        ex = np.array([r[key]["excess"] for r in rows], float)
        d, h = ex[dev], int(dev.sum()) // 2
        t = A._t(d)
        v = {"dev": A._r(d.mean() * 100), "t": A._r(t), "halves": [A._r(d[:h].mean() * 100), A._r(d[h:].mean() * 100)],
             "beat_share": A._r((d > 0).mean() * 100, 1), "holdout": A._r(ex[~dev].mean() * 100),
             "worst_month": A._r(ex.min() * 100),
             "avg_entry_vs_r2_pct": A._r(np.nanmean([r[key]["disc"] if r[key]["disc"] is not None else np.nan for r in rows]) * 100)}
        v["passed"] = bool(t is not None and t >= T_NEED and d.mean() > 0 and d[:h].mean() > 0 and d[h:].mean() > 0
                           and (d > 0).mean() > 0.5 and ex[~dev].mean() > 0)
        if key != "R2":
            df = ex - base
            dd, td = df[dev], A._t(df[dev])
            v["vs_r2"] = {"dev": A._r(dd.mean() * 100), "t": A._r(td), "halves": [A._r(dd[:h].mean() * 100), A._r(dd[h:].mean() * 100)],
                          "holdout": A._r(df[~dev].mean() * 100)}
            v["better"] = bool(td is not None and td >= T_NEED and dd[:h].mean() > 0 and dd[h:].mean() > 0 and df[~dev].mean() > 0)
        res[key] = v
    out = {"schema_version": 1, "prereg": "docs/prereg_r2entry_1206.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": D["dates"][-1], "t_need": T_NEED, "cost_pct": round(A.COST * 100, 3), "months_n": len(rows), "results": res, "months": rows}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run()["results"], ensure_ascii=False, indent=1))
