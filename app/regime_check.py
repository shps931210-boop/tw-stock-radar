"""現行三型回測依大盤狀態拆開（2026-12-19，描述性檢查，不是新規則）。執行：SECTOR_CACHE=1 python -m app.regime_check

每期（約 20 個交易日，月底訊號）依 0050 同期報酬分組：下跌（< −3%）、盤整（−3%～+3%）、大漲（> +3%），另列 2022 年。
比較：穩健（QS）、均衡（BM50_QS）、積極（AI＋S13）、全部股票等權、隨機抽 10 檔（每期 500 次平均）。全部扣同樣成本。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config, db
from . import pit_backtest as pb
from . import sector_study as S
from .aggs13_study import lists
from .aggsurp_study import blend
from .cop_study import cp_at
from .issue_study import growth_at, mask
from .r2s3_study import surge3
from .secsurp_study import surprise_at
from .stsue_study import portfolio3
from .turn_study import comb, eq

OUT = config.ROOT / "history" / "backtest" / "regime.json"


def run(log=print) -> dict:
    from .secsurp_study import portfolio
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
        dv = db.read(con, "SELECT stock_id, year FROM dividends WHERE stock > 0")
        cf = db.read(con, "SELECT stock_id, period, ocf, total_assets FROM financials")
        fe = db.read(con, "SELECT stock_id, period, eps FROM financials")
    fin["avail"] = fin["period"].map(pb.fin_available)
    cf["avail"] = cf["period"].map(pb.fin_available)
    sdiv = {(str(a), int(b)) for a, b in zip(dv["stock_id"], dv["year"])}
    SUE = A.sue_table(fe)
    WS, prev = [], set()
    for p in P:
        ok = [q for q in SUE.index if pb.fin_available(str(q)) <= p["signal"]]
        sue = SUE.loc[ok[-1]].dropna() if ok else pd.Series(dtype=float)
        f = mask(p["f"], "stable", growth_at(fin, sdiv, p["signal"])[0])
        w = portfolio3(f, prev, cp_at(cf, p["f"], p["signal"]), sue, True)
        WS.append(w)
        prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
    WB = [portfolio(p["f"], "balanced", set(), None, False) for p in P]
    WBal = [comb([(0.5, a), (0.5, b)]) for a, b in zip(WS, WB)]
    D = A.load("stocks.db")
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    dates = list(D["dates"])
    WA = []
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        s13 = eq(lists(D, S1, S3, ok[-1], i)[1]) if ok else {}
        WA.append(comb([(0.5, eq(blend(p["f"], surprise_at(S1, p["signal"]), 30))), (0.5, s13)]))
    univ = []
    for p in P:
        f = p["f"]
        u = f[(pd.to_numeric(f["close"], errors="coerce") >= 10) & (pd.to_numeric(f["val"], errors="coerce") >= 5e7) & f["ret"].notna()].index
        univ.append(list(u))
    WE = [eq(u) for u in univ]
    R = {"stable": S.net(P, WS), "balanced": S.net(P, WBal), "aggressive": S.net(P, WA), "equal_all": S.net(P, WE)}
    rng = np.random.default_rng(20261219)
    sims = np.array([S.net(P, [eq(list(rng.choice(u, 10, replace=False))) for u in univ]) for _ in range(500)])
    R["random10"] = list(sims.mean(axis=0))
    b = np.array([p["bench"] for p in P])
    sig = [p["signal"] for p in P]
    groups = {"down": b < -0.03, "flat": (b >= -0.03) & (b <= 0.03), "up": b > 0.03,
              "y2022": np.array([s[:4] == "2022" for s in sig]), "y2019_24": np.array([s < "2025" for s in sig]),
              "y2025_": np.array([s >= "2025" for s in sig]), "all": np.ones(len(P), bool)}
    out = {}
    for g, m in groups.items():
        row = {"periods": int(m.sum()), "bench_avg": round(float(b[m].mean()) * 100, 2),
               "bench_total": round(float(np.prod(1 + b[m]) - 1) * 100, 1)}
        for k, r in R.items():
            r = np.array(r)
            ex = r[m] - b[m]
            row[k] = {"avg_excess": round(float(ex.mean()) * 100, 2), "beat_pct": round(float((ex > 0).mean()) * 100, 0),
                      "total": round(float(np.prod(1 + r[m]) - 1) * 100, 1)}
        row["random10_beat_pct_of_draws"] = round(float((sims[:, m] - b[m]).mean(axis=1).__gt__(0).mean()) * 100, 1)
        out[g] = row
    return {"generated_at": config.now().isoformat(timespec="seconds"), "periods": len(P), "groups": out,
            "rule": "0050 同期報酬 < −3% 下跌、−3%～+3% 盤整、> +3% 大漲；每期約 20 個交易日；全部扣成本。"}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for g, x in r["groups"].items():
        print(g, x["periods"], "0050", x["bench_avg"], x["bench_total"], {k: (v["avg_excess"], v["beat_pct"], v["total"]) for k, v in x.items() if isinstance(v, dict)})
