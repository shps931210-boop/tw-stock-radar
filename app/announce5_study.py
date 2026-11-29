"""公告後反應第五輪（事前登記：docs/prereg_announce5_1130.md）→ history/backtest/announce5.json。

I1：R2 的營收驚喜改成「比同產業好多少」（個股營收驚喜減同產業中位數），只留公司自己的好消息，
去掉整個產業一起好（多半已經反映在股價）的部分。時點、成交、成本、判定都沿用 app/announce_study.py。

用法：python -m app.announce5_study [資料庫檔名]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

from . import announce_study as A
from . import config, db
from . import pit_backtest as pb

STUDY_VERSION = "2026-11-30"
OUT = Path(__file__).resolve().parent.parent / "history" / "backtest" / "announce5.json"
MIN_PEERS = 5
NAMES = {"I1": "月營收：營收驚喜減同產業中位數＞0 且公告期強過 0050，兩者綜合最高 10 檔"}


def relative_surge(S: pd.DataFrame, industry: dict) -> pd.DataFrame:
    """每月個股營收驚喜減同產業（當月有驚喜值的股票 ≥ 5 檔）中位數；產業不足 5 檔記為 NaN。"""
    ind = pd.Series({c: industry.get(c) or "" for c in S.columns})
    out = pd.DataFrame(index=S.index, columns=S.columns, dtype=float)
    for name, cols in ind.groupby(ind).groups.items():
        if not name:
            continue
        sub = S[list(cols)]
        n = sub.notna().sum(axis=1)
        med = sub.median(axis=1).where(n >= MIN_PEERS)
        out[list(cols)] = sub.sub(med, axis=0)
    return out


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    with db.connect(dbname) as con:
        st = db.read(con, "SELECT stock_id, industry FROM stocks")
    S = relative_surge(A.surge_table(D["rev"]), dict(zip(st["stock_id"], st["industry"])))
    dates, M = D["dates"], []
    months = [p for p in S.index if pb.rev_available(str(p)) >= A.START]
    sig = [A._first_on_or_after(dates, pb.rev_available(str(p))) for p in months]
    for k, (ym, i) in enumerate(zip(months, sig)):
        nxt = sig[k + 1] if k + 1 < len(sig) else None
        if i is None or nxt is None or nxt + 1 >= len(dates):
            continue
        P = A.monthly_picks(D, S, ym, i)["R2"]
        M.append({"ym": str(ym), "signal": dates[i], "I1": A.hold(D, P, i + 1, nxt + 1) | {"picks": P}})
    A.NAMES.update(NAMES)
    res = {"I1": A.judge(M, "I1")}
    return {"schema_version": 1, "study_version": STUDY_VERSION, "prereg": "docs/prereg_announce5_1130.md",
            "generated_at": config.now().isoformat(timespec="seconds"), "data_end": dates[-1], "holdout_from": A.HOLDOUT_FROM,
            "cost_pct": round(A.COST * 100, 3), "t_need": A.T_NEED, "results": res, "passed": [k for k, v in res.items() if v["passed"]],
            "monthly": [{k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "picks"}) for k, v in e.items()} for e in M],
            "seconds": round(time.time() - t0)}


if __name__ == "__main__":
    r = run(sys.argv[1] if len(sys.argv) > 1 else "stocks.db")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(r["results"], ensure_ascii=False, indent=1))
