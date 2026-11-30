"""選股改用市值加權（事前登記：docs/prereg_capw_1129.md）→ history/backtest/capw.json。

穩健、均衡型輸 0050 主要輸在大盤上漲期，而 0050 是市值加權、台積電佔很大；我們的選股是等權，等於重押中小型股。
這裡測：模型前 20 名改用市值加權（K1 均衡、K2 穩健）或市值平方根加權（K3 均衡），看上漲期能不能跟上。
期數、名單、持有報酬沿用 app/regime_study.py 的快取（和 selection_study 同一套 20 日不重疊期數、隔天開盤買、扣成本、0050）。

用法：python -m app.capw_study [資料庫檔名]（沒有 data/regime_periods.pkl 會先重算）
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import pit_backtest as pb
from . import regime_study as rs
from . import selection_study as ss

STUDY_VERSION = "2026-11-29"
OUT = Path(__file__).resolve().parent.parent / "history" / "backtest" / "capw.json"
N = 20
T_NEED = 2.4   # 3 個候選的 Bonferroni（單尾 5%）
NAMES = {"K1": "均衡型前 20 名，市值加權", "K2": "穩健型前 20 名，市值加權", "K3": "均衡型前 20 名，市值平方根加權",
         "EQ_B": "均衡型前 20 名等權（對照）", "EQ_S": "穩健型前 20 名等權（對照）"}
SPEC = {"K1": ("balanced", 1.0), "K2": ("stable", 1.0), "K3": ("balanced", 0.5), "EQ_B": ("balanced", 0.0), "EQ_S": ("stable", 0.0)}


def weights(df: pd.DataFrame, mode: str, power: float) -> pd.Series:
    c = f"rk_{mode}"
    top = df[df[c].notna()].sort_values(c).iloc[:N]
    top = top[top["market_cap"].notna() & (top["market_cap"] > 0)] if power else top
    if not len(top):
        return pd.Series(dtype=float)
    w = top["market_cap"].astype(float) ** power if power else pd.Series(1.0, index=top.index)
    return w / w.sum()


def returns(P: list[dict], key: str) -> tuple[list[float], list[float]]:
    """每期成本後報酬；成本＝加碼部分（新權重比舊權重多的部分合計）× 0.585%。另回傳最大單檔權重。"""
    mode, power = SPEC[key]
    out, top_w, prev = [], [], pd.Series(dtype=float)
    for p in P:
        w = weights(p["df"], mode, power) if len(p["df"]) else pd.Series(dtype=float)
        if not len(w):
            out.append(0.0)
            top_w.append(0.0)
            prev = w
            continue
        r = p["df"]["ret"].reindex(w.index).fillna(0.0)      # 買不到的部位當現金
        buy = (w - prev.reindex(w.index).fillna(0)).clip(lower=0).sum()
        out.append(float((w * r).sum() - pb.COST * buy))
        top_w.append(float(w.max()))
        prev = w
    return out, top_w


def judge(P: list[dict], r: list[float], key: str) -> dict:
    v = rs.judge(P, r, "STABLE")              # 共用統計（開發／保留、兩半、上漲下跌期）
    b = np.array([p["bench"] for p in P], float)
    ex = np.array(r, float) - b
    dev = np.array([p["signal"] < rs.HOLDOUT_FROM for p in P])
    idx = np.flatnonzero(dev)
    h1, h2 = idx[: len(idx) // 2], idx[len(idx) // 2:]
    t = ss._t(ex[dev])
    v.pop("reference_only", None)
    v["name"] = NAMES[key]
    if key.startswith("EQ"):
        v["reference_only"] = True
        return v
    v["checks"] = {f"開發段平均贏 0050 且 t ≥ {T_NEED}": bool(ex[dev].mean() > 0 and t is not None and t >= T_NEED),
                   "開發段前後兩半都贏 0050": bool(ex[h1].mean() > 0 and ex[h2].mean() > 0),
                   "保留段平均贏 0050": bool(ex[~dev].mean() > 0)}
    v["passed"] = all(v["checks"].values())
    return v


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    os.environ.setdefault("REGIME_CACHE", "1")
    P = [p for p in rs.collect(dbname, log) if p["bench"] is not None and np.isfinite(p["bench"])]
    R, TW = {}, {}
    for k in NAMES:
        R[k], TW[k] = returns(P, k)
    res = {k: judge(P, R[k], k) for k in NAMES}
    for k in NAMES:
        res[k]["avg_max_weight"] = round(float(np.mean(TW[k])) * 100, 1)
    return {"schema_version": 1, "study_version": STUDY_VERSION, "prereg": "docs/prereg_capw_1129.md",
            "generated_at": config.now().isoformat(timespec="seconds"), "holdout_from": rs.HOLDOUT_FROM, "periods": len(P),
            "cost_pct": round(pb.COST * 100, 3), "t_need": T_NEED, "results": res,
            "passed": [k for k in res if res[k].get("passed")],
            "rows": [{"signal": p["signal"], "bench": round(p["bench"] * 100, 2), **{k: round(R[k][i] * 100, 2) for k in NAMES}}
                     for i, p in enumerate(P)], "seconds": round(time.time() - t0)}


if __name__ == "__main__":
    r = run(sys.argv[1] if len(sys.argv) > 1 else "stocks.db")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, v in r["results"].items():
        print(k, json.dumps({x: v[x] for x in v if x != "name"}, ensure_ascii=False))
