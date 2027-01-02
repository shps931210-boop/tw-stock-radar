"""排除過熱股票（2026-12-03 事前登記：docs/prereg_overheat_1203.md）。

歷史：用 12/1 研究的期別快取（data/norm_periods.pkl，每期三模式原本排名前 30 與報酬），排除過熱股票後取前 10。
實盤：10/8 起已到期的正式精選（history/picks 前 20 名）套同一條規則，和原本前 10 比。
執行：python -m app.overheat_study，輸出 history/backtest/overheat.json。
"""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config
from . import norm_study as NS
from . import pit_backtest as pb

NS.T_NEED = 2.7
T_NEED = 2.7
PCT = 0.8
RULES = ("OH", "V80", "M80")
MODES = NS.MODES
OUT = config.ROOT / "history" / "backtest" / "overheat.json"
PICKS = config.ROOT / "history" / "picks"


def heat(D: dict, i: int) -> pd.DataFrame:
    """訊號日 i 的 60 天年化波動、60 天報酬減 0050，以及在可交易股票裡的百分位。"""
    C = D["C"]
    U = A.universe(D, i)
    w = C.iloc[max(0, i - 60): i + 1]
    vol = w.pct_change().std() * np.sqrt(250)
    b = D["bc"].iloc[i] / D["bc"].iloc[max(0, i - 60)] - 1
    mom = C.iloc[i] / C.iloc[max(0, i - 60)] - 1 - b
    df = pd.DataFrame({"vol": vol, "mom": mom})
    ref = df.reindex(U).dropna()
    vq, mq = ref["vol"].quantile(PCT), ref["mom"].quantile(PCT)
    df["hv"], df["hm"] = df["vol"] >= vq, df["mom"] >= mq
    return df


def excluded(H: pd.DataFrame, rule: str) -> set:
    m = {"OH": H["hv"] & H["hm"], "V80": H["hv"], "M80": H["hm"]}[rule]
    return set(m[m].index)


def pick(order: list[str], ex: set, n: int = NS.N) -> list[str]:
    return [s for s in order if s not in ex][:n]


def history(D: dict, log=print) -> dict:
    P = [p for p in pickle.load(open(NS.CACHE, "rb")) if p["bench"] is not None and np.isfinite(p["bench"])]
    pos = {d: k for k, d in enumerate(D["dates"])}
    H = [heat(D, pos[p["signal"]]) for p in P]
    res, share = {}, {}
    for m, name in MODES.items():
        orders = [[s for s, _ in sorted(p["base"][m].items(), key=lambda x: x[1])] for p in P]
        base = [o[:NS.N] for o in orders]
        rb = NS.net(P, base)
        res[m] = {"name": name, "base": NS.stats(P, rb, None)}
        for r in RULES:
            X = [pick(o, excluded(h, r)) for o, h in zip(orders, H)]
            res[m][r] = NS.stats(P, NS.net(P, X), rb)
            res[m][r]["avg_removed"] = round(float(np.mean([len(set(a) - set(b)) for a, b in zip(base, X)])), 2)
        share[m] = round(float(np.mean([len(set(b) & excluded(h, "OH")) for b, h in zip(base, H)])), 2)
    log(f"歷史 {len(P)} 期")
    return {"periods": len(P), "results": res, "base_overheated_per_period": share}


def _ret(D: dict, ids: list[str], i_in: int, i_out: int) -> float | None:
    r = []
    for s in ids:
        if s not in D["O"]:
            continue
        a, b = D["O"][s].iloc[i_in], D["O"][s].iloc[i_out]
        if np.isfinite(a) and a > 0 and np.isfinite(b):
            r.append(b / a - 1 - pb.COST)
    return float(np.mean(r)) if r else None


def live(D: dict) -> dict:
    dates, last = D["dates"], len(D["dates"]) - 1
    pos = {d: k for k, d in enumerate(dates)}
    out = {}
    for h in (20, 5):
        rows = []
        for f in sorted(PICKS.glob("????-??-??.json")):
            x = json.loads(f.read_text("utf-8"))
            sig = x.get("date")
            if sig not in pos or pos[sig] + 1 + h > last or sig < "2026-10-08":
                continue
            i = pos[sig]
            lists = x.get("rec_picks") or x.get("picks") or {}
            Hh = heat(D, i)
            b = D["bo"].iloc[i + 1 + h] / D["bo"].iloc[i + 1] - 1
            if not np.isfinite(b):
                continue
            row = {"signal": sig, "bench": round(b * 100, 2)}
            for m in MODES:
                order = [c["stock_id"] for c in (lists.get(m) or [])[:20]]
                if not order:
                    continue
                v = {"base": _ret(D, order[:10], i + 1, i + 1 + h)}
                for r in RULES:
                    v[r] = _ret(D, pick(order, excluded(Hh, r)), i + 1, i + 1 + h)
                row[m] = {k: None if y is None else round((y - b) * 100, 2) for k, y in v.items()}
            rows.append(row)
        avg = {m: {k: round(float(np.mean([r[m][k] for r in rows if m in r and r[m].get(k) is not None])), 2)
                   for k in ("base",) + RULES} for m in MODES}
        out[f"h{h}"] = {"batches": len(rows), "avg_excess_vs_0050": avg, "rows": rows}
    return out


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    log(f"資料載入 {time.time() - t0:.0f} 秒，到 {D['dates'][-1]}")
    hres = history(D, log)
    L = live(D)
    imp = [f"{m}_{r}" for m in MODES for r in RULES if hres["results"][m][r]["improves"]]
    return {"schema_version": 1, "prereg": "docs/prereg_overheat_1203.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "data_end": D["dates"][-1], "t_need": T_NEED, "pct": PCT, "history": hres, "live": L, "improves": imp,
            "passed": [f"{m}_{r}" for m in MODES for r in RULES if hres["results"][m][r]["passed"]], "seconds": round(time.time() - t0)}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for m, v in r["history"]["results"].items():
        b = v["base"]
        print(m, "base dev", b["dev"].get("avg_excess") if isinstance(b["dev"], dict) else b["dev"], "holdout", b["holdout"].get("avg_excess") if isinstance(b["holdout"], dict) else b["holdout"])
        for k in RULES:
            print("  ", k, json.dumps({x: v[k][x] for x in ("vs_base", "improves", "passed", "avg_removed")}, ensure_ascii=False))
    print("live", json.dumps({k: (x["batches"], x["avg_excess_vs_0050"]) for k, x in r["live"].items()}, ensure_ascii=False))
    print("improves", r["improves"], "passed", r["passed"])
