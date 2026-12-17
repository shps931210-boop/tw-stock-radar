"""R2 加停損（2026-12-03 事前登記：docs/prereg_r2stop_1203.md）。

同一批 R2 事件；每天收盤檢查，觸發後隔天開盤賣、改買 0050 到原出場日（多扣 0.1%）。
S10／S15：收盤比進場價跌 10%／15%；T12：比進場後最高收盤回落 12%。
執行：python -m app.r2stop_study，輸出 history/backtest/r2stop.json。
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import announce_study as A
from . import config

T_NEED = 2.4
SWITCH = 0.001
RULES = {"S10": ("fixed", 0.10), "S15": ("fixed", 0.15), "T12": ("trail", 0.12)}
OUT = config.ROOT / "history" / "backtest" / "r2stop.json"


def stock_ret(D: dict, sid: str, i_in: int, i_out: int, rule) -> tuple[float | None, bool]:
    O, C, bo = D["O"][sid], D["C"][sid], D["bo"]
    o_in = O.iloc[i_in]
    if not np.isfinite(o_in) or o_in <= 0:
        return None, False
    kind, lim = rule if rule else (None, None)
    peak = o_in
    if kind:
        for k in range(i_in, i_out):
            c = C.iloc[k]
            if not np.isfinite(c):
                continue
            peak = max(peak, c)
            ref = o_in if kind == "fixed" else peak
            if c / ref - 1 <= -lim and k + 1 < i_out:
                o_s = O.iloc[k + 1]
                if not np.isfinite(o_s):
                    o_s = c
                b = bo.iloc[i_out] / bo.iloc[k + 1]
                if not np.isfinite(b):
                    b = 1.0
                return float(o_s / o_in * b * (1 - SWITCH) - 1 - A.COST), True
    o_out = O.iloc[i_out] if i_out < len(D["dates"]) else np.nan
    if not np.isfinite(o_out):
        last = C.iloc[i_in:i_out + 1].dropna()
        o_out = float(last.iloc[-1]) if len(last) else np.nan
    return (float(o_out / o_in - 1 - A.COST), False) if np.isfinite(o_out) else (None, False)


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    E = A.monthly_events(D)
    pos = {d: k for k, d in enumerate(D["dates"])}
    log(f"{len(E)} 個 R2 事件，{time.time() - t0:.0f} 秒")
    rows = []
    for e in E:
        i_in, i_out = pos[e["entry"]], pos[e["exit"]]
        b = D["bo"].iloc[i_out] / D["bo"].iloc[i_in] - 1
        if not np.isfinite(b):
            continue                                   # 0050 沒有開盤價（2025-06 分割月），和 announce_study.hold 一樣跳過
        row = {"signal": e["signal"], "bench": float(b)}
        for key, rule in [("R2", None)] + list(RULES.items()):
            rs = [stock_ret(D, s, i_in, i_out, rule) for s in e["R2"]["picks"]]
            r = [x for x, _ in rs if x is not None]
            row[key] = {"excess": float(np.mean(r) - b) if r else None, "stopped": int(sum(f for _, f in rs))}
        rows.append(row)
    dev = np.array([r["signal"] < A.HOLDOUT_FROM for r in rows])
    res = {}
    for key in ["R2"] + list(RULES):
        ex = np.array([r[key]["excess"] for r in rows], float)
        d, h = ex[dev], int(dev.sum()) // 2
        t = A._t(d)
        v = {"dev": A._r(d.mean() * 100), "t": A._r(t), "halves": [A._r(d[:h].mean() * 100), A._r(d[h:].mean() * 100)],
             "beat_share": A._r((d > 0).mean() * 100, 1), "holdout": A._r(ex[~dev].mean() * 100),
             "holdout_beat": A._r((ex[~dev] > 0).mean() * 100, 1), "worst_month": A._r(ex.min() * 100),
             "stopped_per_month": A._r(np.mean([r[key]["stopped"] for r in rows]), 1)}
        v["passed"] = bool(t is not None and t >= T_NEED and d.mean() > 0 and d[:h].mean() > 0 and d[h:].mean() > 0
                           and (d > 0).mean() > 0.5 and ex[~dev].mean() > 0)
        if key != "R2":
            base = np.array([r["R2"]["excess"] for r in rows], float)
            df = ex - base
            dd, td = df[dev], A._t(df[dev])
            v["vs_r2"] = {"dev": A._r(dd.mean() * 100), "t": A._r(td), "halves": [A._r(dd[:h].mean() * 100), A._r(dd[h:].mean() * 100)],
                          "holdout": A._r(df[~dev].mean() * 100)}
            v["better"] = bool(td is not None and td >= T_NEED and dd[:h].mean() > 0 and dd[h:].mean() > 0 and df[~dev].mean() > 0)
            v["harmless"] = bool(v["passed"] and dd.mean() * 100 >= -0.3 and df[~dev].mean() * 100 >= -0.3 and ex.min() > base.min())
        res[key] = v
    out = {"schema_version": 1, "prereg": "docs/prereg_r2stop_1203.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": D["dates"][-1], "t_need": T_NEED, "cost_pct": round(A.COST * 100, 3), "results": res, "months": rows}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run()["results"], ensure_ascii=False, indent=1))
