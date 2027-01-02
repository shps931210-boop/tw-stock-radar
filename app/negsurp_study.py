"""排除月營收不如預期的股票（2026-12-05 事前登記：docs/prereg_negsurp_1205.md）。執行：python -m app.negsurp_study。"""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config
from . import norm_study as NS
from . import overheat_study as O
from . import pit_backtest as pb

NS.T_NEED = 2.6
RULES = ("NS1", "NS2")
OUT = config.ROOT / "history" / "backtest" / "negsurp.json"


def latest(S: pd.DataFrame, sig: str) -> pd.Series:
    ok = [p for p in S.index if pb.rev_available(str(p)) <= sig]
    return S.loc[max(ok)] if ok else pd.Series(dtype=float)


def excl(s: pd.Series, uni, rule: str) -> set:
    s = s.dropna()
    if rule == "NS1":
        return set(s[s < 0].index)
    ref = s.reindex(uni).dropna()
    return set(s[s <= ref.quantile(0.2)].index) if len(ref) else set()


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    S = A.surge_table(D["rev"])
    pos = {d: k for k, d in enumerate(D["dates"])}
    P = [p for p in pickle.load(open(NS.CACHE, "rb")) if p["bench"] is not None and np.isfinite(p["bench"])]
    E = [{r: excl(latest(S, p["signal"]), A.universe(D, pos[p["signal"]]), r) for r in RULES} for p in P]
    res = {}
    for m, name in NS.MODES.items():
        orders = [[s for s, _ in sorted(p["base"][m].items(), key=lambda x: x[1])] for p in P]
        base = [o[:NS.N] for o in orders]
        rb = NS.net(P, base)
        res[m] = {"name": name, "base": NS.stats(P, rb, None)}
        for r in RULES:
            X = [O.pick(o, e[r]) for o, e in zip(orders, E)]
            res[m][r] = NS.stats(P, NS.net(P, X), rb)
            res[m][r]["avg_removed"] = round(float(np.mean([len(set(a) - set(b)) for a, b in zip(base, X)])), 2)
    # 實盤：10/8 起已到期的正式精選（和 overheat_study.live 同一套對帳）
    dates, last = D["dates"], len(D["dates"]) - 1
    live = {}
    for h in (20, 5):
        rows = []
        for f in sorted(O.PICKS.glob("????-??-??.json")):
            x = json.loads(f.read_text("utf-8"))
            sig = x.get("date")
            if sig not in pos or pos[sig] + 1 + h > last or sig < "2026-10-08":
                continue
            i = pos[sig]
            b = D["bo"].iloc[i + 1 + h] / D["bo"].iloc[i + 1] - 1
            if not np.isfinite(b):
                continue
            lists = x.get("rec_picks") or x.get("picks") or {}
            s = latest(S, sig)
            row = {"signal": sig}
            for m in NS.MODES:
                order = [c["stock_id"] for c in (lists.get(m) or [])[:20]]
                if not order:
                    continue
                v = {"base": O._ret(D, order[:10], i + 1, i + 1 + h)}
                for r in RULES:
                    v[r] = O._ret(D, O.pick(order, excl(s, A.universe(D, i), r)), i + 1, i + 1 + h)
                row[m] = {k: None if y is None else (y - b) * 100 for k, y in v.items()}
            rows.append(row)
        live[f"h{h}"] = {"batches": len(rows), "avg": {m: {k: round(float(np.mean([r[m][k] for r in rows if m in r and r[m][k] is not None])), 2)
                                                         for k in ("base",) + RULES} for m in NS.MODES}}
    out = {"schema_version": 1, "prereg": "docs/prereg_negsurp_1205.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": D["dates"][-1], "t_need": 2.6, "history": res, "live": live,
           "improves": [f"{m}_{r}" for m in NS.MODES for r in RULES if res[m][r]["improves"]],
           "passed": [f"{m}_{r}" for m in NS.MODES for r in RULES if res[m][r]["passed"]], "seconds": round(time.time() - t0)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    r = run()
    for m, v in r["history"].items():
        print(m, "holdout base", v["base"]["holdout"]["avg_excess"])
        for k in RULES:
            print("  ", k, v[k]["vs_base"], "holdout", v[k]["holdout"]["avg_excess"], "removed", v[k]["avg_removed"], v[k]["improves"], v[k]["passed"])
    print("live", json.dumps(r["live"], ensure_ascii=False))
    print("improves", r["improves"], "passed", r["passed"])
