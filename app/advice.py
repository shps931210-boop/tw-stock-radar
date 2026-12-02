"""和 0050 比的證據＋月營收強勢名單（R2）給首頁用。

2026-12-01 原本提案「沒有證據時首頁直接建議 0050」（docs/proposal_0050_default_1201.md），12/2 使用者否決：
網站主體仍是個股「能不能買、怎麼進場、何時出場」，0050 只當一行比較。stance／headline 只留作紀錄，前端不再用來改版面。

只讀已經存在的結果檔，不改任何分數或選股：
- history/backtest/ai_pit.json：三種模式前 10 名的歷史回測，和 0050 比總報酬。
- history/predictions/scorecard.json：開盤前封存、事後到期的 20 日真實預測（前 10 名扣成本相對 0050）。
- history/backtest/plan_audit.json：網站「三項條件都符合」等買賣結論本身的回測。
- history/predictions/announce/results.json：正在觀察的公告規則（R2、Q1、G2、E1）的前瞻到期結果。

切換條件寫死在這裡（EDGE_*），不能從網站或設定檔修改：
某條規則前瞻到期 ≥ 5 批、平均贏 0050、贏的批次過半，首頁才顯示「這條規則目前有優勢」；
就算出現，也只是顯示證據，升級成正式建議仍要使用者同意（OFFICIAL 預設空的）。
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config

EDGE_MIN_BATCHES = 5
EDGE_MIN_MEAN = 0.0      # 平均超額（百分點）要大於這個
EDGE_MIN_BEAT = 50.0     # 贏 0050 的批次比例（%）要大於這個
TOP_N = "10"
OFFICIAL: tuple[str, ...] = ()  # 使用者同意升級的規則代號；目前沒有
MODE_NAMES = {"stable": "穩健型", "balanced": "均衡型", "aggressive": "積極型"}


def _read(p: Path):
    try:
        return json.loads(p.read_text("utf-8"))
    except (OSError, ValueError):
        return None


def _backtest(root: Path) -> dict | None:
    r = _read(root / "history" / "backtest" / "ai_pit.json")
    if not r or not r.get("modes"):
        return None
    modes = []
    for k, v in r["modes"].items():
        s = (v.get("top") or {}).get(TOP_N)
        if not s:
            continue
        modes.append({"mode": k, "name": MODE_NAMES.get(k, v.get("name") or k), "total": s.get("total"),
                      "mdd": s.get("mdd"), "win_share": s.get("win_vs_bench"), "bench_total": s.get("bench_total")})
    if not modes:
        return None
    bench = modes[0]["bench_total"]
    return {"start": r.get("start"), "end": r.get("data_end"), "top": int(TOP_N), "bench_total": bench, "modes": modes,
            "any_beat": any(m["total"] is not None and bench is not None and m["total"] > bench for m in modes),
            "source": "history/backtest/ai_pit.json"}


def _forward(root: Path) -> dict | None:
    r = _read(root / "history" / "predictions" / "scorecard.json")
    h = ((r or {}).get("horizons") or {}).get("20") or {}
    v = h.get("v21") or {}
    if not v.get("n"):
        return None
    return {"batches": v["n"], "net_excess": v.get("top10_net_excess"), "first": r.get("first"), "last": r.get("last"),
            "source": "history/predictions/scorecard.json"}


def _plans(root: Path) -> dict | None:
    r = _read(root / "history" / "backtest" / "plan_audit.json")
    if not r:
        return None
    sw = (r.get("swing") or {}).get("S-BUY") or {}
    lg = (r.get("long") or {}).get("L-BUY") or {}
    return {"swing_passed": bool(sw.get("passed")), "long_passed": bool(lg.get("passed")),
            "any_passed": bool(sw.get("passed") or lg.get("passed")), "source": "history/backtest/plan_audit.json"}


def edge(rule: dict) -> bool:
    m, mean, beat = rule.get("matured") or 0, rule.get("mean_excess"), rule.get("beat_share")
    return m >= EDGE_MIN_BATCHES and mean is not None and mean > EDGE_MIN_MEAN and beat is not None and beat > EDGE_MIN_BEAT


def _rules(root: Path) -> list[dict]:
    r = _read(root / "history" / "predictions" / "announce" / "results.json")
    names = {"R2": "月營收超乎預期，公告期間股價強過 0050", "Q1": "季報獲利超乎預期，公告期間股價強過 0050",
             "G2": "季報營業利益率比去年提升，公告期間股價強過 0050", "E1": "季報由虧轉盈，公告期間股價強過 0050"}
    summ = (r or {}).get("summary") or {}
    out = []
    for k in ("R2", "Q1", "G2", "E1"):
        s = summ.get(k) or {}
        row = {"rule": k, "name": names[k], "sealed": s.get("sealed") or 0, "matured": s.get("matured") or 0,
               "mean_excess": s.get("mean_excess"), "beat_share": s.get("beat_share")}
        row["need"] = max(0, EDGE_MIN_BATCHES - row["matured"])
        row["edge"] = edge(row)
        row["official"] = row["edge"] and k in OFFICIAL
        out.append(row)
    return out


def _r2(root: Path) -> dict | None:
    """月營收名單（R2）：歷史回測（history/backtest/announce.json）＋這個月的名單與到今天的表現（announce_shadow.current）。"""
    bt = ((_read(root / "history" / "backtest" / "announce.json") or {}).get("results") or {}).get("R2")
    cur = _read(root / "history" / "predictions" / "announce" / "current.json")
    if not bt and not cur:
        return None
    out = {"backtest": None, "current": None}
    if bt:
        out["backtest"] = {k: bt.get(k) for k in ("dev_excess", "dev_t", "dev_beat_share", "events_dev", "holdout_excess",
                                                  "holdout_beat_share", "events_holdout", "big_loss_pct", "passed")}
        out["backtest"] |= {"dev_from": "2019-01", "holdout_from": "2025-01"}
    if cur and cur.get("picks"):
        xs = [p["since_entry"] for p in cur["picks"] if p.get("since_entry") is not None]
        avg = round(sum(xs) / len(xs), 2) if xs else None
        b = cur.get("bench_since_entry")
        out["current"] = {**cur, "avg_since_entry": avg, "excess_since_entry": round(avg - b, 2) if avg is not None and b is not None else None}
    return out


def build(root: Path | None = None) -> dict:
    root = root or config.ROOT
    bt, fw, pl, rules = _backtest(root), _forward(root), _plans(root), _rules(root)
    edges = [r for r in rules if r["edge"]]
    # 選股本身要「歷史回測或買賣結論回測贏 0050」而且「真實到期至少 5 批也贏」，兩者都有才算
    hist_ok = bool(bt and bt["any_beat"]) or bool(pl and pl["any_passed"])
    live_ok = bool(fw and fw["batches"] >= EDGE_MIN_BATCHES and (fw["net_excess"] or 0) > 0)
    picks_beat = hist_ok and live_ok
    stance = "picks" if picks_beat else ("edge" if edges else "use_0050")
    head = {"use_0050": "今天的建議：以 0050 為主",
            "edge": "今天的建議：以 0050 為主，有規則開始出現優勢",
            "picks": "AI 量化選股目前有贏 0050 的證據"}[stance]
    return {"schema_version": 1, "stance": stance, "headline": head, "backtest": bt, "forward": fw, "plans": pl,
            "rules": rules, "r2": _r2(root), "edge_rules": [r["rule"] for r in edges],
            "rule": {"min_batches": EDGE_MIN_BATCHES, "min_mean": EDGE_MIN_MEAN, "min_beat": EDGE_MIN_BEAT,
                     "note": "某條規則前瞻到期至少 5 批、平均贏 0050、贏的批次過半，才會顯示有優勢；升級成正式建議要使用者同意"},
            "doc": "docs/proposal_0050_default_1201.md"}
