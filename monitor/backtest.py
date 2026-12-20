"""回測：多視窗績效（3/5/10/15/20/25/30 年）、綜合評分、分段組合最佳化。"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime

import numpy as np
import pandas as pd

from . import hedge as H
from . import strategy as S
from .config import RESULTS_DIR, TZ_TW, load_selected, save_selected
from .indicators import compute_features

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 準備資料
# ---------------------------------------------------------------------------
def market_inputs(settings: dict, mk: str, data: dict) -> dict:
    m = settings["markets"][mk]
    px = data["markets"][mk]["index"]
    chips = data["markets"][mk].get("chips")
    f = compute_features(px, vix=data.get("vix"), chips=chips)
    rf = data.get("rf")
    nav = S.leveraged_nav(f["close"], m["proxy"], rf)
    if m.get("cash_rate") is None and rf is not None and len(rf):
        cr = rf.reindex(f.index).ffill().bfill().fillna(0.02).to_numpy(dtype=float) / 252
    else:
        cr = np.full(len(f), float(m.get("cash_rate") or 0.0) / 252)
    return {"f": f, "nav": nav, "cash_rate": cr, "th": m["thresholds"], "trade_cost": float(m["trade_cost"])}


def evaluate(inp: dict, combo: dict, settings: dict, act: S.ActionCfg, keep: bool = False) -> dict:
    bt = settings["backtest"]
    st = S.run_strategy(inp["f"], combo, inp["th"], act)
    sim = S.simulate(inp["nav"], st["target"], inp["trade_cost"], int(bt.get("execution_lag", 1)),
                     inp["cash_rate"], st["events"], int(bt.get("signal_eval_days", 20)))
    first_valid = int(np.argmax(st["mode"] != S.WARMUP)) if (st["mode"] != S.WARMUP).any() else len(st["mode"]) - 1
    wins = window_table(inp["f"].index, sim["equity"], inp["nav"], sim["events"], sim["sells"],
                        bt["windows_years"], first_valid, float(bt.get("min_window_coverage", 0.9)),
                        sim["exposure"])
    out = {"combo": combo, "windows": wins, "first_valid": first_valid}
    if keep:
        out.update({"state": st, "sim": sim})
    return out


def window_table(dates: pd.DatetimeIndex, equity: np.ndarray, nav: np.ndarray, events: list[dict],
                 sells: list[dict], years_list: list[int], first_valid: int, min_cov: float,
                 exposure: np.ndarray) -> list[dict]:
    rows = []
    end = dates[-1]
    for yrs in years_list:
        target_start = end - pd.DateOffset(years=yrs)
        s = int(dates.searchsorted(target_start))
        s = max(s, first_valid + 1)
        if s >= len(dates) - 20:
            rows.append({"years": yrs, "available": False})
            continue
        span = (end - dates[s]).days / 365.25
        if span / yrs < min_cov:
            rows.append({"years": yrs, "available": False, "span": span})
            continue
        eq = equity[s:] / equity[s]
        bh = nav[s:] / nav[s]
        cagr = eq[-1] ** (1 / span) - 1
        bh_cagr = bh[-1] ** (1 / span) - 1
        mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1))
        bh_mdd = float(np.min(bh / np.maximum.accumulate(bh) - 1))
        dr = np.diff(eq) / eq[:-1]
        sharpe = float(np.mean(dr) / np.std(dr) * np.sqrt(252)) if np.std(dr) > 0 else 0.0
        evs = [e for e in events if e["i"] >= s]
        judged = [e for e in evs if e["win"] is not None]
        n_win = sum(1 for e in judged if e["win"])
        sl = [x for x in sells if x["j"] >= s]
        rows.append({
            "years": yrs, "available": True, "span": span, "start": dates[s].strftime("%Y-%m-%d"),
            "cagr": cagr, "bh_cagr": bh_cagr, "excess": cagr - bh_cagr,
            "total": eq[-1] - 1, "bh_total": bh[-1] - 1,
            "mdd": mdd, "bh_mdd": bh_mdd, "sharpe": sharpe,
            "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
            "bh_calmar": bh_cagr / abs(bh_mdd) if bh_mdd < 0 else np.nan,
            "signals": len(evs), "judged": len(judged), "wins": n_win,
            "win_rate": n_win / len(judged) if judged else np.nan,
            "trade_wins": sum(1 for x in sl if x["win"]), "trades": len(sl),
            "trade_win_rate": (sum(1 for x in sl if x["win"]) / len(sl)) if sl else np.nan,
            "exposure": float(np.mean(exposure[s:])),
        })
    return rows


def summarize(res: dict) -> dict:
    """把多個視窗濃縮成評分用的數字。"""
    w = [r for r in res["windows"] if r.get("available")]
    if not w:
        return {"excess": np.nan, "win": np.nan, "risk": np.nan, "n_win": 0}
    excess = float(np.mean([r["excess"] for r in w]))
    # 勝率用「縮減估計」(wins+2)/(n+4)，避免訊號太少的組合靠運氣拿到 100%
    win = float(np.mean([(r["wins"] + 2) / (r["judged"] + 4) for r in w]))
    risk = float(np.nanmean([r["calmar"] if r["calmar"] == r["calmar"] else 0 for r in w]))
    mdd_gain = float(np.mean([r["mdd"] - r["bh_mdd"] for r in w]))
    return {"excess": excess, "win": win, "risk": risk, "mdd_gain": mdd_gain, "n_win": len(w)}


def score(results: list[dict], weights: dict) -> pd.DataFrame:
    rows = []
    for r in results:
        s = summarize(r)
        rows.append({"key": S.combo_key(r["combo"]), "combo": r["combo"], **s})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["kid"] = df["key"].map(str)
    for col in ("excess", "win", "risk"):
        df[f"rk_{col}"] = df[col].rank(pct=True, method="average").fillna(0)
    df["score"] = (weights.get("return", 0.45) * df["rk_excess"] + weights.get("win_rate", 0.35) * df["rk_win"]
                   + weights.get("risk", 0.20) * df["rk_risk"])
    # 同分時偏好較簡單的組合
    df["complexity"] = df["combo"].apply(lambda c: (c["filter"] != "none") + (c["trim"] == "any")
                                         + (c.get("exit_level", 0) > 0) + bool(c.get("left_stop")))
    return df.sort_values(["score", "complexity"], ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 分段組合最佳化
# ---------------------------------------------------------------------------
def optimize(settings: dict, mk: str, inp: dict, act: S.ActionCfg, progress=None) -> tuple[dict, pd.DataFrame, dict]:
    bt = settings["backtest"]
    weights = bt.get("score_weights", {})
    top_k = int(bt.get("top_k", 6))
    has_chips = chip_years(inp["f"]) >= min(bt["windows_years"])  # 籌碼至少涵蓋最短回測視窗才納入比較
    filters = [x for x in S.FILTERS_BY_MARKET[mk] if has_chips or x in ("none", "vix")]
    evaluated: dict = {}

    def run(c):
        k = S.combo_key(c)
        if k not in evaluated:
            evaluated[k] = evaluate(inp, c, settings, act)
        return evaluated[k]

    def best(cands, k):
        df = score([run(c) for c in cands], weights)
        return [r for r in df["combo"].head(k)]

    t0 = time.time()
    base = dict(S.DEFAULT_COMBO)
    st1 = [dict(base, regime=r, crash=c) for r in S.REGIMES for c in S.CRASHES]
    top = best(st1, top_k)
    if progress: progress(f"{mk} 第1段（多空判斷×黑天鵝）完成：{len(st1)} 組")
    st2 = [dict(t, left=l, right=r) for t in top for l in S.LEFTS for r in S.RIGHTS]
    top = best(st2 + top, top_k)
    if progress: progress(f"{mk} 第2段（左側×右側）完成：{len(st2)} 組")
    st3 = [dict(t, trim=tr, rebuy=rb, max_trim=mt) for t in top for tr in S.TRIMS for rb in S.REBUYS
           for mt in (0.10, 0.20)]
    top = best(st3 + top, top_k)
    if progress: progress(f"{mk} 第3段（高檔調節×買回）完成：{len(st3)} 組")
    st4 = [dict(t, filter=fl, exit_level=el, left_stop=ls) for t in top for fl in filters for el in (0.0, 0.2)
           for ls in (False, True)]
    best(st4 + top, top_k)
    if progress: progress(f"{mk} 第4段（籌碼濾網×出場保留×左側停損）完成：{len(st4)} 組")

    table = score(list(evaluated.values()), weights)
    best_combo = table.iloc[0]["combo"]
    sw = None
    if bt.get("param_sweep_enabled", True):
        sw = param_sweep(settings, mk, inp, act, best_combo, progress)
        best_combo = sw["final"]
    meta = {"evaluated": len(evaluated) + (sw["evaluated"] if sw else 0), "seconds": round(time.time() - t0, 1)}
    return best_combo, table, {**meta, "evaluated_results": evaluated, "sweep": sw}


# ---------------------------------------------------------------------------
# 主流程：回測所有市場並輸出結果
# ---------------------------------------------------------------------------
def run_backtests(settings: dict, data: dict, optimize_markets: bool = True, progress=print,
                  sweep_only: bool = False) -> dict:
    act = S.ActionCfg.from_settings(settings)
    selected = load_selected()
    bt = settings["backtest"]
    summary = {"generated_at": datetime.now(TZ_TW).strftime("%Y-%m-%d %H:%M"), "markets": {}}
    for mk in settings["markets"]:
        try:
            px = data["markets"][mk]["index"]
            if px is None or len(px) < 300:
                progress(f"{mk}：資料不足，略過回測")
                summary.setdefault("skipped", {})[mk] = {"span_years": 0.0, "need_years": None,
                                                         "data_start": None, "data_end": None}
                continue
            inp = market_inputs(settings, mk, data)
            f = inp["f"]
            span_years = (f.index[-1] - f.index[0]).days / 365.25
            need = min(bt["windows_years"]) * float(bt.get("min_window_coverage", 0.9)) + 0.9  # +約 200 日暖機
            if span_years < need:
                progress(f"{mk}：資料只有 {span_years:.1f} 年，不足以回測（GitHub Actions 取得完整歷史後會自動補上）")
                summary.setdefault("skipped", {})[mk] = {
                    "span_years": round(span_years, 1), "need_years": round(need, 1),
                    "data_start": f.index[0].strftime("%Y-%m-%d"), "data_end": f.index[-1].strftime("%Y-%m-%d")}
                continue
            full_history = span_years >= 0.9 * max(bt["windows_years"])
            chip_mk = uses_chips(settings, mk)
            cy = chip_years(f)
            chips_ok = (not chip_mk) or cy >= min(bt["windows_years"])
            sel = selected.get(mk, {})
            locked = bool(sel.get("locked")) and sel.get("combo")
            table = None
            sweep_summary = None
            if optimize_markets and not locked:
                best_combo, table, meta = optimize(settings, mk, inp, act, progress)
                evaluated = meta.pop("evaluated_results")
                sw = meta.pop("sweep", None)
                if sw:
                    sweep_summary = sweep_outputs(mk, sw, settings)
            elif sweep_only:
                best_combo = dict(S.DEFAULT_COMBO, **(sel.get("combo") or {}))
                sw = param_sweep(settings, mk, inp, act, best_combo, progress)
                best_combo = sw["final"]
                sweep_summary = sweep_outputs(mk, sw, settings)
                meta, evaluated = {"evaluated": sw["evaluated"]}, {}
            else:
                best_combo = sel.get("combo") or dict(S.DEFAULT_COMBO)
                meta, evaluated = {}, {}
            res = evaluate(inp, best_combo, settings, act, keep=True)
            default_res = evaluate(inp, dict(S.DEFAULT_COMBO), settings, act)
            hres = None
            if H.enabled_for(settings, mk):
                if "hedge_rule" not in best_combo:  # 舊版鎖定組合沒有避險設定 → 用 settings.yaml 的預設規則
                    best_combo = dict(best_combo, hedge_rule=(settings.get("futures") or {}).get("default_rule", "none"),
                                      hedge_ratio=1.0)
                best_combo = dict(S.DEFAULT_COMBO, **best_combo)
                hres = H.run_hedged(inp, best_combo, act, H.fut_cfg(settings), int(bt.get("execution_lag", 1)),
                                    st=res["state"])

            # 輸出檔案
            wdf = pd.DataFrame(res["windows"])
            wdf.to_csv(RESULTS_DIR / f"{mk}_windows.csv", index=False)
            eq = pd.DataFrame({"strategy": res["sim"]["equity"], "buy_hold": inp["nav"],
                               "index": f["close"].to_numpy(), "exposure": res["sim"]["exposure"]},
                              index=f.index)
            if hres is not None:
                eq["hedged"] = hres["sim"]["equity"]
                eq["hedge"] = hres["sim"]["hedge"]
            eq.iloc[res["first_valid"]:].resample("W-FRI").last().dropna().to_csv(RESULTS_DIR / f"{mk}_equity.csv")
            if table is not None:
                top = table.head(20).copy()
                top_rows = []
                for _, r in top.iterrows():
                    w = {x["years"]: x for x in evaluated[r["key"]]["windows"] if x.get("available")}
                    row = {"score": round(r["score"], 4), "excess_cagr_avg": r["excess"], "win_rate_avg": r["win"],
                           "calmar_avg": r["risk"], **{k: v for k, v in r["combo"].items()}}
                    for y in bt["windows_years"]:
                        if y in w:
                            row[f"cagr_{y}y"] = w[y]["cagr"]
                            row[f"win_{y}y"] = w[y]["win_rate"]
                            row[f"mdd_{y}y"] = w[y]["mdd"]
                    top_rows.append(row)
                pd.DataFrame(top_rows).to_csv(RESULTS_DIR / f"{mk}_top_combos.csv", index=False)

            ev = pd.DataFrame([{**e, "date": f.index[e["i"]].strftime("%Y-%m-%d"),
                                "index_close": float(f["close"].iloc[e["i"]])} for e in res["sim"]["events"]])
            if not ev.empty:
                ev.drop(columns=["i"]).to_csv(RESULTS_DIR / f"{mk}_signals.csv", index=False)

            # 是否套用最佳組合
            if ((optimize_markets and not locked) or sweep_only) and bt.get("auto_apply", True):
                selected[mk] = {
                    "combo": best_combo,
                    "source": "optimizer",
                    "selected_at": summary["generated_at"],
                    "data_span": f"{f.index[0].date()} ~ {f.index[-1].date()}",
                    "full_history": bool(full_history),
                    "chips_included": bool(chips_ok) if chip_mk else None,
                    # 有完整 30 年資料（台股另需籌碼資料）時自動鎖定，之後每週回測只更新報表、不會頻繁切換策略
                    "locked": bool(full_history and chips_ok),
                }
                if full_history and not chips_ok:
                    selected[mk]["note"] = ("以 30 年價格資料最佳化（此次沒有足夠的籌碼資料）；"
                                            "GitHub Actions 取得外資／期貨／融資籌碼後會自動把籌碼濾網納入再最佳化一次並鎖定")
            summary["markets"][mk] = {
                "data_start": f.index[0].strftime("%Y-%m-%d"), "data_end": f.index[-1].strftime("%Y-%m-%d"),
                "span_years": round(span_years, 1), "full_history": bool(full_history),
                "combo": best_combo, "windows": res["windows"], "default_windows": default_res["windows"],
                "evaluated": meta.get("evaluated", 0), "seconds": meta.get("seconds", 0),
                "chips_from": _first_valid(f, CHIP_COLS) if cy > 0 else None,
                "chip_years": cy,
                "chip_days": chip_days(f),
                "chips_included": bool(chips_ok) if chip_mk else None,
                "manual": data["markets"][mk].get("manual"),
            }
            if hres is not None:
                fc = H.fut_cfg(settings)
                hsim = hres["sim"]
                fv = res["first_valid"]
                ts = H.hedge_trade_stats(hsim["trades"], fv + 1)
                summary["markets"][mk]["hedge"] = {
                    "rule": best_combo.get("hedge_rule"), "ratio": float(best_combo.get("hedge_ratio") or 1.0),
                    "rule_text": H.rule_text(best_combo.get("hedge_rule"), act.left_steps),
                    "rule_short": H.rule_short(best_combo.get("hedge_rule")),
                    "instrument": fc["instrument"],
                    "windows": H.window_stats(f.index, hsim["equity"], inp["nav"], bt["windows_years"], fv,
                                              float(bt.get("min_window_coverage", 0.9)), hsim["trades"]),
                    "stats": ts, "forced": hsim["forced"],
                    "time_hedged": float(np.mean(hsim["hedge"][fv + 1:] > 0)),
                    "trades": H.trade_list(hsim["trades"], f.index, f["close"].to_numpy(float), last=15),
                    "periods": {k: v for k, v in H.period_stats(f.index, hsim["equity"], fv).items()},
                    "spot_periods": {k: v for k, v in H.period_stats(f.index, res["sim"]["equity"], fv).items()
                                     if k != "periods"},
                }
            prev = load_summary().get("markets", {}).get(mk, {})
            if sweep_summary:
                summary["markets"][mk]["sweep"] = sweep_summary
            elif prev.get("sweep"):
                summary["markets"][mk]["sweep"] = prev["sweep"]
            # MUU：用費半訊號操作「美光 2 倍」的模擬
            if mk == "US":
                muu = _muu_check(settings, data, res, inp)
                if muu:
                    summary["markets"][mk]["muu_windows"] = muu
            progress(f"{mk} 回測完成：最佳組合 {S.short_name(best_combo)}")
        except Exception as e:  # noqa: BLE001 — 單一市場失敗不影響其他市場與每日監測
            import traceback
            traceback.print_exc()
            progress(f"⚠️ {mk} 回測失敗：{e}（沿用上一次結果，每日監測照常更新）")
            summary.setdefault("errors", {})[mk] = f"{type(e).__name__}: {e}"
    # 這次沒跑成（資料不足或失敗）的市場：保留上一次的回測結果
    for mk, prev in load_summary().get("markets", {}).items():
        if mk in settings["markets"] and mk not in summary["markets"]:
            summary["markets"][mk] = dict(prev, stale=True)
            summary.get("skipped", {}).pop(mk, None)
    save_selected(selected)
    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=_json_default)
    return summary


CHIP_COLS = ["foreign_net", "fut_foreign_oi", "margin_bal"]


def chip_days(f: pd.DataFrame) -> int:
    """籌碼資料（外資買賣超／外資台指期未平倉／融資）實際有值的交易日數。"""
    cols = [c for c in CHIP_COLS if c in f.columns]
    return int(f[cols].notna().any(axis=1).sum()) if cols else 0


def chip_years(f: pd.DataFrame) -> float:
    """籌碼資料實際有值的年數（以每年約 245 個交易日估算）。"""
    return round(chip_days(f) / 245.0, 2)


def uses_chips(settings: dict, mk: str) -> bool:
    """這個市場的最佳化是否應該包含籌碼濾網（台股＝是；美股沒有籌碼資料）。"""
    return bool(settings["markets"][mk].get("chips")) and any(
        x not in ("none", "vix") for x in S.FILTERS_BY_MARKET.get(mk, []))


def _first_valid(f: pd.DataFrame, cols: list[str]) -> str | None:
    idx = f[cols].dropna(how="all").index
    return idx[0].strftime("%Y-%m-%d") if len(idx) else None


def _muu_check(settings: dict, data: dict, res: dict, inp: dict) -> list[dict] | None:
    h = settings["holdings"].get("MUU", {})
    und = h.get("underlying")
    mu = data["assets"].get(und) if und else None
    if mu is None or len(mu) < 300:
        return None
    f = inp["f"]
    mu_close = mu["Close"].reindex(f.index).ffill()
    proxy = dict(settings["markets"]["US"]["proxy"], leverage=h.get("proxy_leverage", 2))
    nav = S.leveraged_nav(mu_close.bfill(), proxy, data.get("rf"))
    ok = mu_close.notna().to_numpy()
    if ok.sum() < 300:
        return None
    first = int(np.argmax(ok))
    bt = settings["backtest"]
    sim = S.simulate(nav, res["state"]["target"], inp["trade_cost"], int(bt.get("execution_lag", 1)),
                     inp["cash_rate"], res["state"]["events"], int(bt.get("signal_eval_days", 20)))
    return window_table(f.index, sim["equity"], nav, sim["events"], sim["sells"], bt["windows_years"],
                        max(first, res["first_valid"]), float(bt.get("min_window_coverage", 0.9)), sim["exposure"])


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return str(o)


def load_summary() -> dict:
    p = RESULTS_DIR / "summary.json"
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


# ---------------------------------------------------------------------------
# 參數掃描：調節比例 × 次數、左側規則 × 分批間距（含樣本內／樣本外驗證）
# ---------------------------------------------------------------------------
SWEEP_DEFAULTS = {
    "US": {"trim_steps": [0.025, 0.05, 0.075, 0.10, 0.15, 0.20], "trim_counts": [1, 2, 3],
           "event_gaps": [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15],
           "bias60_first": [0.06, 0.08, 0.10, 0.12, 0.15], "bias60_gap": [0.03, 0.04, 0.06, 0.08, 0.10],
           "dd_first": [0.15, 0.20, 0.25, 0.30], "dd_gap": [0.05, 0.08, 0.10, 0.12, 0.15],
           "left_shares": [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]},
    "TW": {"trim_steps": [0.025, 0.05, 0.075, 0.10, 0.15, 0.20], "trim_counts": [1, 2, 3],
           "event_gaps": [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10],
           "bias60_first": [0.04, 0.06, 0.08, 0.10, 0.12], "bias60_gap": [0.02, 0.03, 0.04, 0.06, 0.08],
           "dd_first": [0.10, 0.15, 0.20, 0.25], "dd_gap": [0.04, 0.06, 0.08, 0.10],
           "left_shares": [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]},
}
EVENT_LEFTS = ("vix_fear", "rsi_kd", "boll_lower", "granville4")


def _sweep_cfg(settings: dict, mk: str) -> dict:
    cfg = dict(SWEEP_DEFAULTS.get(mk, SWEEP_DEFAULTS["US"]))
    cfg.update((settings.get("backtest", {}).get("param_sweep", {}) or {}).get(mk, {}) or {})
    return cfg


def period_stats(dates: pd.DatetimeIndex, equity: np.ndarray, nav: np.ndarray, events: list[dict],
                 s: int, e: int) -> dict:
    e = min(e, len(dates))
    eq = equity[s:e] / equity[s]
    bh = nav[s:e] / nav[s]
    yrs = max((dates[e - 1] - dates[s]).days / 365.25, 0.25)
    cagr = eq[-1] ** (1 / yrs) - 1
    bh_cagr = bh[-1] ** (1 / yrs) - 1
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1))
    judged = [x for x in events if s <= x["i"] < e and x["win"] is not None]
    wins = sum(1 for x in judged if x["win"])
    return {"cagr": cagr, "bh_cagr": bh_cagr, "excess": cagr - bh_cagr, "mdd": mdd,
            "win": (wins + 2) / (len(judged) + 4), "raw_win": wins / len(judged) if judged else np.nan,
            "n": len(judged), "calmar": cagr / abs(mdd) if mdd < 0 else 0.0}


def _rank_composite(df: pd.DataFrame, prefix: str, weights: dict) -> pd.Series:
    rk = lambda c: df[f"{prefix}{c}"].rank(pct=True).fillna(0)  # noqa: E731
    return weights.get("return", 0.45) * rk("excess") + weights.get("win_rate", 0.35) * rk("win") + \
        weights.get("risk", 0.20) * rk("calmar")


def _spearman(a: pd.Series, b: pd.Series) -> float:
    m = a.notna() & b.notna()
    if m.sum() < 4:
        return float("nan")
    return float(np.corrcoef(a[m].rank(), b[m].rank())[0, 1])


def _smooth(df: pd.DataFrame, group: str, row: str, col: str, val: str = "score") -> pd.Series:
    """穩健度：每格分數與上下左右鄰格平均（中心權重 2）— 選「高原」而不是單一尖峰，降低過度擬合。"""
    out = pd.Series(np.nan, index=df.index)
    for _, sub in df.groupby(group):
        piv = sub.pivot_table(index=row, columns=col, values=val, aggfunc="mean")
        rows, cols, A = list(piv.index), list(piv.columns), piv.to_numpy(dtype=float)
        S = np.full_like(A, np.nan)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                if np.isnan(A[i, j]):
                    continue
                vals, w = [A[i, j] * 2], 2
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < A.shape[0] and 0 <= jj < A.shape[1] and not np.isnan(A[ii, jj]):
                        vals.append(A[ii, jj])
                        w += 1
                S[i, j] = sum(vals) / w
        for idx, r in sub.iterrows():
            out[idx] = S[rows.index(r[row]), cols.index(r[col])]
    return out


def _sweep_rows(results: list[dict], settings: dict, inp: dict, split: int, first_valid: int, weights: dict,
                kind: str) -> pd.DataFrame:
    sc = score(results, weights).set_index("kid")
    dates = inp["f"].index
    rows = []
    for r in results:
        c = r["combo"]
        k = S.combo_key(c)
        ev = r["sim"]["events"]
        is_ = period_stats(dates, r["sim"]["equity"], inp["nav"], ev, first_valid + 1, split)
        oos = period_stats(dates, r["sim"]["equity"], inp["nav"], ev, split, len(dates))
        w = {x["years"]: x for x in r["windows"] if x.get("available")}
        kid = str(k)
        row = {"key": k, "combo": c, "score": float(sc.at[kid, "score"]),
               "excess": float(sc.at[kid, "excess"]), "win": float(sc.at[kid, "win"]),
               "risk": float(sc.at[kid, "risk"]),
               **{f"is_{a}": b for a, b in is_.items()}, **{f"oos_{a}": b for a, b in oos.items()}}
        for y, x in w.items():
            row[f"cagr_{y}y"], row[f"mdd_{y}y"], row[f"win_{y}y"] = x["cagr"], x["mdd"], x["win_rate"]
        if kind == "trim":
            row.update({"rule": c["trim"], "step": S.trim_step_of(c) if c["trim"] != "none" else 0.0,
                        "count": S.trim_count_of(c) if c["trim"] != "none" else 0,
                        "n_trims": sum(1 for e in ev if e["kind"] == "trim"),
                        "trim_hit": _kind_hit(ev, "trim")})
        else:
            row.update({"rule": c["left"], "first": float(c.get("left_first") or 0.0),
                        "gap": float(c.get("left_gap") or 0.0),
                        "n_left": sum(1 for e in ev if e["kind"] == "left"),
                        "left_hit": _kind_hit(ev, "left")})
        rows.append(row)
    df = pd.DataFrame(rows)
    df["is_score"] = _rank_composite(df, "is_", weights)
    df["oos_score"] = _rank_composite(df, "oos_", weights)
    return df


def _kind_hit(events: list[dict], kind: str) -> float:
    j = [e for e in events if e["kind"] == kind and e["win"] is not None]
    return sum(1 for e in j if e["win"]) / len(j) if j else np.nan


def _weighted_win(events: list[dict], s: int) -> float:
    """資金加權勝率：每筆買賣依「部位變動大小」加權（比例只改金額、不改時點，用這個看錢押在哪邊比較準）。"""
    num = den = 0.0
    for e in events:
        if e["i"] < s or e.get("win") is None:
            continue
        b = e["before"] if e["before"] == e["before"] else 0.0
        z = abs((e["after"] or 0.0) - b)
        if z < 1e-9:
            continue
        num += z * bool(e["win"])
        den += z
    return num / den if den else float("nan")


def _share_sweep(settings: dict, inp: dict, act: S.ActionCfg, final: dict, run, first_valid: int,
                 cfg: dict) -> tuple[pd.DataFrame, dict]:
    """④ 左右側比例：空頭時「左側摸底」與「右側確認」的資金分配。

    比例只改每批金額、不改進出場時點 → 訊號勝率幾乎不變，差別在報酬與回撤：
    V 轉型空頭左側多賺更多、長空頭左側多跌更深。為了不押注某一種空頭，
    把歷史切成「前後兩段」與「三段」（不重疊），每段算出與該段最佳比例的年化差距，
    選「最大差距最小」的比例（minimax regret）；同分取 30 年回撤較小、再取最接近原設定者。
    資料未滿 30 年（缺少 2000、2008 型長空頭樣本）時只列出結果、不調整，維持 settings.yaml 的比例。
    """
    bt = settings["backtest"]
    dates = inp["f"].index
    n = len(dates)
    span = (dates[-1] - dates[0]).days / 365.25
    full = span >= 0.9 * max(bt["windows_years"])
    lo = first_valid + 1
    cuts = {"h": [lo, lo + (n - lo) // 2, n], "t": [lo, lo + (n - lo) // 3, lo + 2 * (n - lo) // 3, n]}
    rows = []
    for sh in cfg.get("left_shares") or SWEEP_DEFAULTS["TW"]["left_shares"]:
        r = run(dict(final, left_share=round(float(sh), 4)))
        eq, ev = r["sim"]["equity"], r["sim"]["events"]
        row = {"share": round(float(sh), 4)}
        for tag, cs in cuts.items():
            for k in range(len(cs) - 1):
                st = period_stats(dates, eq, inp["nav"], ev, cs[k], cs[k + 1])
                row[f"{tag}{k + 1}_cagr"], row[f"{tag}{k + 1}_mdd"] = st["cagr"], st["mdd"]
        fs = period_stats(dates, eq, inp["nav"], ev, lo, n)
        row["full_cagr"], row["full_mdd"] = fs["cagr"], fs["mdd"]
        row["wwin"] = _weighted_win(ev, lo)
        for x in r["windows"]:
            if x.get("available"):
                y = x["years"]
                row[f"cagr_{y}y"], row[f"mdd_{y}y"], row[f"win_{y}y"] = x["cagr"], x["mdd"], x["win_rate"]
        rows.append(row)
    df = pd.DataFrame(rows)
    pcols = [c for c in df.columns if c[0] in "ht" and c[1].isdigit() and c.endswith("_cagr")]
    reg = pd.concat([df[c].max() - df[c] for c in pcols], axis=1)
    reg.columns = pcols
    df["regret_h"] = reg[[c for c in pcols if c.startswith("h")]].max(axis=1)
    df["regret_t"] = reg[[c for c in pcols if c.startswith("t")]].max(axis=1)
    df["regret"] = reg.max(axis=1)
    pref = float(act.left_share)
    order = df.assign(_d=(df["share"] - pref).abs()).sort_values(["regret", "full_mdd", "_d"],
                                                                  ascending=[True, False, True])
    best = float(order.iloc[0]["share"])
    df["picked"] = np.isclose(df["share"], best) & bool(full)
    periods = {tag: [[dates[cs[k]].strftime("%Y-%m-%d"), dates[cs[k + 1] - 1].strftime("%Y-%m-%d")]
                     for k in range(len(cs) - 1)] for tag, cs in cuts.items()}
    meta = {"applied": bool(full), "pick": best if full else None, "best_on_data": best, "pref": pref,
            "periods": periods, "span_years": round(span, 1), "need_years": round(0.9 * max(bt["windows_years"]), 1)}
    return df, meta


def _share_hedge_sweep(settings: dict, inp: dict, act: S.ActionCfg, final: dict, run, first_valid: int,
                       cfg: dict, mk: str) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """④ 左右側比例 × 期貨空單避險規則 × 避險比例（台股）一起選。

    同樣用「分段最大落差最小」：歷史切成前後兩段與三段，每個組合在每段與「該段最佳組合」的年化差距取最大值，
    選最大落差最小者；回測中被追繳保證金（強制回補）超過 max_margin_calls 次的組合不採用（實務上難以執行）。
    """
    bt = settings["backtest"]
    fc = H.fut_cfg(settings)
    lag = int(bt.get("execution_lag", 1))
    f = inp["f"]
    dates = f.index
    idx = f["close"].to_numpy(float)
    span = (dates[-1] - dates[0]).days / 365.25
    full = span >= 0.9 * max(bt["windows_years"])
    rules, ratios = H.candidates(settings)
    max_forced = int((settings.get("futures") or {}).get("max_margin_calls", 3))
    shares = [round(float(x), 4) for x in (cfg.get("left_shares") or SWEEP_DEFAULTS["TW"]["left_shares"])]
    mincov = float(bt.get("min_window_coverage", 0.9))
    rows = []
    sims = {}
    states = {}
    for sh in shares:
        combo = dict(final, left_share=sh)
        spot = run(dict(combo, hedge_rule="none", hedge_ratio=1.0))  # 現貨回測（訊號勝率用）
        st = spot["state"]
        basis = H.hedge_basis(st, combo, act, fc.get("basis", "all"))
        for rule in rules:
            if rule not in states:
                states[rule] = H.hedge_state(f, st, rule, act.left_steps)
            for ratio in ([1.0] if rule == "none" else ratios):
                sim = H.simulate_hedged(dates, inp["nav"], idx, st["target"], states[rule] * ratio * basis,
                                        inp["trade_cost"], lag, inp["cash_rate"], fc)
                ps = H.period_stats(dates, sim["equity"], first_valid)
                ts = H.hedge_trade_stats(sim["trades"], first_valid + 1)
                row = {"share": sh, "rule": rule, "ratio": ratio, "forced": sim["forced"], "h_n": ts["n"],
                       "h_win": ts["win_rate"], "h_avg": ts["avg_pnl"], "h_days": ts["avg_days"],
                       "h_time": float(np.mean(sim["hedge"][first_valid + 1:] > 0)),
                       **{k: v for k, v in ps.items() if k != "periods"}}
                for w in H.window_stats(dates, sim["equity"], inp["nav"], bt["windows_years"], first_valid, mincov):
                    if w.get("available"):
                        row[f"cagr_{w['years']}y"], row[f"mdd_{w['years']}y"] = w["cagr"], w["mdd"]
                for x in spot["windows"]:
                    if x.get("available"):
                        row[f"win_{x['years']}y"] = x["win_rate"]
                row["wwin"] = _weighted_win(spot["sim"]["events"], first_valid + 1)
                rows.append(row)
                periods = ps["periods"]
    df = pd.DataFrame(rows)
    pcols = [c for c in df.columns if c[0] in "ht" and c[1].isdigit() and c.endswith("_cagr")]
    ok = df["forced"] <= max_forced
    base_df = df[ok] if ok.any() else df
    reg = pd.concat([base_df[c].max() - df[c] for c in pcols], axis=1)
    reg.columns = pcols
    df["regret"] = reg.max(axis=1)
    df["regret_h"] = reg[[c for c in pcols if c.startswith("h")]].max(axis=1)
    df["regret_t"] = reg[[c for c in pcols if c.startswith("t")]].max(axis=1)
    df["eligible"] = ok
    pref = float(act.left_share)
    order = df[df["eligible"]].assign(_d=(df["share"] - pref).abs()).sort_values(
        ["regret", "forced", "full_mdd", "_d"], ascending=[True, True, False, True])
    best = order.iloc[0]
    pick, rule_p, ratio_p = float(best["share"]), str(best["rule"]), float(best["ratio"])
    if not full:
        rule_p = str((settings.get("futures") or {}).get("default_rule", "none"))
        ratio_p = 1.0
    same = (df["rule"] == rule_p) & np.isclose(df["ratio"], ratio_p)
    share_df = df[same].copy().sort_values("share")
    share_df["picked"] = np.isclose(share_df["share"], pick) & bool(full)
    at = np.isclose(df["share"], pick if full else pref)
    hedge_df = df[at].copy().sort_values(["regret", "forced"])
    none_row = df[at & (df["rule"] == "none")]
    meta = {"applied": bool(full), "pick": pick if full else None, "best_on_data": pick, "pref": pref,
            "periods": periods, "span_years": round(span, 1), "need_years": round(0.9 * max(bt["windows_years"]), 1),
            "hedged": True, "hedge_rule": rule_p, "hedge_ratio": ratio_p, "instrument": fc["instrument"],
            "max_margin_calls": max_forced,
            "none_at_pick": {k: (None if isinstance(v, float) and np.isnan(v) else v)
                             for k, v in none_row.iloc[0].to_dict().items()} if len(none_row) else None}
    return share_df, meta, hedge_df


def param_sweep(settings: dict, mk: str, inp: dict, act: S.ActionCfg, base: dict, progress=None) -> dict:
    cfg = _sweep_cfg(settings, mk)
    weights = settings["backtest"].get("score_weights", {})
    base = dict(S.DEFAULT_COMBO, **base)
    ref = evaluate(inp, base, settings, act, keep=True)
    first_valid = ref["first_valid"]
    split = first_valid + (len(inp["f"]) - first_valid) // 2
    cache: dict = {}

    def run(c):
        k = S.combo_key(c)
        if k not in cache:
            cache[k] = evaluate(inp, c, settings, act, keep=True)
        return cache[k]

    # ① 調節：觸發規則 × 每次比例 × 最多次數（另含「不調節」）
    trim_c = [dict(base, trim="none", trim_step=0.05, max_trim=0.0)]
    for rule in [t for t in S.TRIMS if t != "none"]:
        for st in cfg["trim_steps"]:
            for k in cfg["trim_counts"]:
                trim_c.append(dict(base, trim=rule, trim_step=float(st), max_trim=round(float(st) * k, 6)))
    trim_res = [run(c) for c in trim_c]
    tdf = _sweep_rows(trim_res, settings, inp, split, first_valid, weights, "trim")
    tdf["smooth"] = _smooth(tdf, "rule", "step", "count")
    tdf = tdf.sort_values(["smooth", "score"], ascending=False).reset_index(drop=True)
    # 次數再多也沒被用到（結果完全相同）時，選次數最少的（更保守）
    top = tdf.iloc[0]
    same = tdf[(tdf["rule"] == top["rule"]) & (np.isclose(tdf["step"], top["step"]))
               & (np.isclose(tdf["excess"], top["excess"])) & (np.isclose(tdf["risk"], top["risk"]))]
    pick = same.sort_values("count").index[0]
    tdf = pd.concat([tdf.loc[[pick]], tdf.drop(index=pick)]).reset_index(drop=True)
    if progress:
        progress(f"{mk} 參數掃描①：調節比例 {len(trim_c)} 組完成")
    bt = tdf.iloc[0]["combo"]

    # ② 左側：規則 × 第一批門檻 × 分批間距
    base2 = dict(base, trim=bt["trim"], trim_step=bt.get("trim_step"), max_trim=bt.get("max_trim"))
    left_c = []
    for rule in EVENT_LEFTS:
        for g in cfg["event_gaps"]:
            left_c.append(dict(base2, left=rule, left_first=None, left_gap=float(g)))
    for rule, fk, gk in (("bias60", "bias60_first", "bias60_gap"), ("dd", "dd_first", "dd_gap")):
        for a in cfg[fk]:
            for g in cfg[gk]:
                left_c.append(dict(base2, left=rule, left_first=float(a), left_gap=float(g)))
    left_res = [run(c) for c in left_c]
    ldf = _sweep_rows(left_res, settings, inp, split, first_valid, weights, "left")
    ldf["smooth"] = _smooth(ldf, "rule", "first", "gap")
    ldf = ldf.sort_values(["smooth", "score"], ascending=False).reset_index(drop=True)
    if progress:
        progress(f"{mk} 參數掃描②：左側規則×間距 {len(left_c)} 組完成")

    # ③ 交叉確認：前 3 名調節 × 前 3 名左側
    tops_t = [tdf.iloc[0]["combo"]] + [c for c in tdf["combo"].tolist()[1:]
                                       if not (c["trim"] == bt["trim"] and np.isclose(S.trim_step_of(c), S.trim_step_of(bt)))][:2]
    tops_l = ldf.head(3)["combo"].tolist()
    joint_c = [dict(lc, trim=tc["trim"], trim_step=tc.get("trim_step"), max_trim=tc.get("max_trim"))
               for tc in tops_t for lc in tops_l]
    joint_res = [run(c) for c in joint_c]
    pool = score(list(cache.values()), weights).set_index("kid")
    jk = list(dict.fromkeys(str(S.combo_key(c)) for c in joint_c))
    jsc = pool.loc[jk].sort_values("score", ascending=False)
    final = jsc.iloc[0]["combo"]
    pref = str(S.combo_key(joint_c[0]))
    if pref in jsc.index and np.isclose(jsc.at[pref, "score"], jsc.iloc[0]["score"]):
        final = jsc.at[pref, "combo"]

    # ④ 左右側比例（空頭時左側摸底 vs 右側確認的資金分配）；台股另與「期貨空單避險」一起選
    hedge_df = None
    if H.enabled_for(settings, mk):
        share_df, share_meta, hedge_df = _share_hedge_sweep(settings, inp, act, final, run, first_valid, cfg, mk)
        final = dict(final, hedge_rule=share_meta["hedge_rule"], hedge_ratio=share_meta["hedge_ratio"])
    else:
        share_df, share_meta = _share_sweep(settings, inp, act, final, run, first_valid, cfg)
    if share_meta["applied"]:
        final = dict(final, left_share=share_meta["pick"])
    run(final)
    share_msg = (f"{mk} 參數掃描④：左右側比例{'×期貨避險' if hedge_df is not None else ''} 完成 → "
                 + (f"左側 {share_meta['pick']:.0%}" if share_meta["applied"]
                    else f"資料未滿 30 年，維持左側 {act.left_share:.0%}")
                 + (f"；避險 {H.rule_short(share_meta['hedge_rule'])}×{share_meta['hedge_ratio']:.0%}"
                    if hedge_df is not None else ""))
    dates = inp["f"].index
    # 你原本的設定（每次 5%、最多 3 次；左側間距用 settings.yaml）→ 與最佳值比較
    # 最佳為「不調節」時，原設定仍以「有調節」比較（用掃描中表現最好的觸發條件），才看得出調節的影響
    pref_trim = final["trim"]
    if pref_trim == "none":
        alt = tdf[tdf["rule"] != "none"]
        pref_trim = alt.iloc[0]["rule"] if len(alt) else "boll_rsi"
    pref = dict(final, trim=pref_trim, trim_step=float(act.trim_step), max_trim=round(float(act.trim_step) * 3, 6),
                left_first=None, left_gap=None, left_share=None)
    pres = run(pref)

    def wsum(res):
        return [{k: x.get(k) for k in ("years", "available", "start", "cagr", "bh_cagr", "mdd", "bh_mdd", "win_rate",
                                       "wins", "judged", "trade_win_rate", "signals")} for x in res["windows"]]
    compare = {
        "pref_combo": pref, "pref_windows": wsum(pres), "final_windows": wsum(fres := cache[S.combo_key(final)]),
        "pref_in": period_stats(dates, pres["sim"]["equity"], inp["nav"], pres["sim"]["events"], first_valid + 1, split),
        "pref_out": period_stats(dates, pres["sim"]["equity"], inp["nav"], pres["sim"]["events"], split, len(dates)),
    }
    val = {
        "split_date": dates[split].strftime("%Y-%m-%d"),
        "in_sample": period_stats(dates, fres["sim"]["equity"], inp["nav"], fres["sim"]["events"], first_valid + 1, split),
        "out_sample": period_stats(dates, fres["sim"]["equity"], inp["nav"], fres["sim"]["events"], split, len(dates)),
        "base_in": period_stats(dates, ref["sim"]["equity"], inp["nav"], ref["sim"]["events"], first_valid + 1, split),
        "base_out": period_stats(dates, ref["sim"]["equity"], inp["nav"], ref["sim"]["events"], split, len(dates)),
        "trim_is_oos_corr": _spearman(tdf["is_score"], tdf["oos_score"]),
        "left_is_oos_corr": _spearman(ldf["is_score"], ldf["oos_score"]),
        "trim_oos_pct": float(tdf["oos_score"].rank(pct=True).iloc[0]),
        "left_oos_pct": float(ldf["oos_score"].rank(pct=True).iloc[0]),
    }
    jdf = pd.DataFrame([{"combo": S.short_name(r["combo"]), "score": r["score"], "excess": r["excess"],
                         "win": r["win"], "risk": r["risk"]} for _, r in jsc.iterrows()])
    if progress:
        progress(f"{mk} 參數掃描③：交叉確認完成 → {S.short_name(final)}")
        progress(share_msg)
    return {"final": final, "trim": tdf, "left": ldf, "joint": jdf, "validation": val, "base": base,
            "evaluated": len(cache), "compare": compare, "share": share_df, "share_meta": share_meta,
            "hedge": hedge_df}


def sweep_outputs(mk: str, sw: dict, settings: dict) -> dict:
    """存 CSV、畫熱力圖，回傳給 summary.json 的精簡結果。"""
    tdf, ldf = sw["trim"], sw["left"]
    drop = ["key", "combo"]
    tdf.drop(columns=drop).to_csv(RESULTS_DIR / f"{mk}_sweep_trim.csv", index=False)
    ldf.drop(columns=drop).to_csv(RESULTS_DIR / f"{mk}_sweep_left.csv", index=False)
    sw["joint"].to_csv(RESULTS_DIR / f"{mk}_sweep_joint.csv", index=False)
    fin = sw["final"]
    th = settings["markets"][mk]["thresholds"]
    # 每種調節比例取最佳次數（給 README 的精簡表）
    trule = fin["trim"]
    # 最佳＝不調節時，表格改列「次佳觸發條件」在各比例的結果（與不調節對照）
    shown = trule if trule != "none" else (tdf[tdf["rule"] != "none"].iloc[0]["rule"]
                                          if (tdf["rule"] != "none").any() else "none")
    tsub = tdf[tdf["rule"] == shown]
    rk = "smooth" if "smooth" in tdf.columns else "score"  # 與最終挑選相同的排序依據
    by_step = tsub.sort_values(rk, ascending=False).groupby("step").head(1)
    if trule != "none":  # 🏆 那一列一定顯示「最終採用」的次數
        fstep, fcount = S.trim_step_of(fin), S.trim_count_of(fin)
        exact = tsub[((tsub["step"] - fstep).abs() < 1e-9) & (tsub["count"] == fcount)]
        if len(exact):
            by_step = pd.concat([by_step[(by_step["step"] - fstep).abs() >= 1e-9], exact.head(1)])
    by_step = by_step.sort_values("step")
    none_row = tdf[tdf["rule"] == "none"].head(1)
    lrule = fin["left"]
    lsub = ldf[ldf["rule"] == lrule]
    if lrule in S.STEP_LEFTS:
        # 固定在最終採用的「第一批門檻」，比較不同間距（🏆 列＝最終設定）
        f0 = float(fin.get("left_first") or 0.0)
        same = lsub[(lsub["first"] - f0).abs() < 1e-9]
        rkl = "smooth" if "smooth" in ldf.columns else "score"
        by_gap = same if len(same) else lsub.sort_values(rkl, ascending=False).groupby("gap").head(1)
        by_gap = by_gap.sort_values("gap")
    else:
        by_gap = lsub.sort_values("gap")
    best_rule_left = ldf.sort_values("smooth", ascending=False).groupby("rule").head(1)

    def pick(r, extra):
        d = {k: (None if (isinstance(r.get(k), float) and np.isnan(r.get(k))) else r.get(k)) for k in extra}
        for y in settings["backtest"]["windows_years"]:
            if f"cagr_{y}y" in r and r[f"cagr_{y}y"] == r[f"cagr_{y}y"]:
                d[f"cagr_{y}y"] = r[f"cagr_{y}y"]
                d[f"mdd_{y}y"] = r[f"mdd_{y}y"]
        return d

    base_cols = ["score", "smooth", "excess", "win", "risk", "is_score", "oos_score", "oos_cagr", "oos_mdd"]
    out = {
        "final": fin,
        "trim_rule": trule,
        "trim_rule_shown": shown,
        "trim_by_step": [pick(r, ["step", "count"] + base_cols + ["n_trims", "trim_hit"]) for _, r in by_step.iterrows()],
        "trim_none": pick(none_row.iloc[0], base_cols) if len(none_row) else None,
        "left_rule": lrule,
        "left_by_gap": [pick(r, ["first", "gap"] + base_cols + ["n_left", "left_hit"]) for _, r in by_gap.iterrows()],
        "left_best_per_rule": [pick(r, ["rule", "first", "gap"] + base_cols) for _, r in best_rule_left.iterrows()],
        "validation": sw["validation"],
        "compare": sw.get("compare"),
        "evaluated": sw["evaluated"],
        "thresholds_desc": S.left_rule_text(fin, th, int(settings.get("action", {}).get("left_steps", 3))),
    }
    sdf, smeta = sw.get("share"), sw.get("share_meta")
    if sdf is not None and len(sdf):
        sdf.to_csv(RESULTS_DIR / f"{mk}_sweep_share.csv", index=False)
        keep = ["share", "regret", "regret_h", "regret_t", "full_cagr", "full_mdd", "wwin", "picked"]
        recs = []
        for r in sdf.to_dict("records"):
            d = {k: r.get(k) for k in keep}
            for k, v in r.items():
                if k.startswith(("cagr_", "mdd_", "win_", "h1_", "h2_", "t1_", "t2_", "t3_")):
                    d[k] = v
            recs.append({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in d.items()})
        out["share"] = {**smeta, "rows": recs}
    hdf = sw.get("hedge")
    if hdf is not None and len(hdf):
        hdf.to_csv(RESULTS_DIR / f"{mk}_sweep_hedge.csv", index=False)
        keep_h = ["rule", "ratio", "regret", "forced", "h_n", "h_win", "h_avg", "h_days", "h_time", "full_cagr",
                  "full_mdd", "eligible", "h1_cagr", "h2_cagr", "t1_cagr", "t2_cagr", "t3_cagr"]
        recs = []
        for r in hdf.to_dict("records"):
            d = {k: r.get(k) for k in keep_h}
            d.update({k: v for k, v in r.items() if k.startswith(("cagr_", "mdd_"))})
            d["rule_short"] = H.rule_short(d["rule"])
            recs.append({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in d.items()})
        out["hedge_rules"] = recs
    _sweep_chart(mk, tdf, ldf, fin, sdf, smeta)
    return out


def _sweep_chart(mk: str, tdf: pd.DataFrame, ldf: pd.DataFrame, fin: dict,
                 sdf: pd.DataFrame | None = None, smeta: dict | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .config import IMG_DIR

    has_share = sdf is not None and len(sdf) > 1
    fig, axes = plt.subplots(1, 3 if has_share else 2, figsize=(17.5 if has_share else 12, 4.6), dpi=90)
    trule = fin["trim"]
    if trule == "none" and (tdf["rule"] != "none").any():  # 最佳＝不調節 → 畫次佳觸發條件做對照
        rk = "smooth" if "smooth" in tdf.columns else "score"
        trule = tdf[tdf["rule"] != "none"].sort_values(rk, ascending=False).iloc[0]["rule"]
    sub = tdf[tdf["rule"] == trule]
    if len(sub):
        piv = sub.pivot_table(index="step", columns="count", values="score")
        ax = axes[0]
        im = ax.imshow(piv.to_numpy(), cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(piv.columns)), [f"x{c}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)), [f"{s * 100:g}%" for s in piv.index])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.to_numpy()[i, j]
                star = "*" if (abs(piv.index[i] - S.trim_step_of(fin)) < 1e-9 and piv.columns[j] == S.trim_count_of(fin)) else ""
                ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=9)
        ax.set_xlabel("max number of trims")
        ax.set_ylabel("trim size per signal")
        ax.set_title(f"Trim sweep ({trule}) - score (* = chosen)" if trule == fin["trim"]
                     else f"Trim sweep ({trule}) - best is NO trim", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axes[1]
    lrule = fin["left"]
    if lrule in S.STEP_LEFTS:
        sub = ldf[ldf["rule"] == lrule]
        piv = sub.pivot_table(index="first", columns="gap", values="score")
        im = ax.imshow(piv.to_numpy(), cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(piv.columns)), [f"{g * 100:g}%" for g in piv.columns])
        ax.set_yticks(range(len(piv.index)), [f"{a * 100:g}%" for a in piv.index])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.to_numpy()[i, j]
                star = "*" if (abs(piv.index[i] - float(fin.get("left_first") or 0)) < 1e-9
                               and abs(piv.columns[j] - float(fin.get("left_gap") or 0)) < 1e-9) else ""
                ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=9)
        ax.set_xlabel("gap between tranches")
        ax.set_ylabel("1st tranche threshold")
        fig.colorbar(im, ax=ax, fraction=0.046)
    else:
        for rule in EVENT_LEFTS:
            sub = ldf[ldf["rule"] == rule].sort_values("gap")
            ax.plot(sub["gap"] * 100, sub["score"], marker="o", lw=2 if rule == lrule else 1,
                    label=rule + (" (chosen)" if rule == lrule else ""))
        g = float(fin.get("left_gap") or 0)
        ax.axvline(g * 100, color="k", ls="--", lw=0.8)
        ax.set_xlabel("min. extra drop between tranches (%)")
        ax.set_ylabel("score")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    ax.set_title(f"Left-side sweep ({lrule}) - score", fontsize=10)
    if has_share:
        ax = axes[2]
        x = sdf["share"] * 100
        for col, lab, st_ in (("h1_cagr", "1st half CAGR", "-"), ("h2_cagr", "2nd half CAGR", "-"),
                              ("full_cagr", "full-period CAGR", "--")):
            if col in sdf:
                ax.plot(x, sdf[col] * 100, st_, marker="o", ms=3, label=lab)
        ax.set_xlabel("left-side (bottom-fishing) share of bear-market capital (%)")
        ax.set_ylabel("CAGR %")
        ax2 = ax.twinx()
        ax2.plot(x, sdf["full_mdd"] * 100, color="#c62828", lw=1, alpha=0.7, label="full-period max drawdown")
        ax2.set_ylabel("max drawdown %", color="#c62828")
        pick = (smeta or {}).get("pick") or (smeta or {}).get("best_on_data")
        if pick is not None:
            ax.axvline(float(pick) * 100, color="k", ls="--", lw=0.8)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left")
        ax.grid(alpha=0.3)
        applied = (smeta or {}).get("applied")
        ax.set_title("Left/right split - " + ("chosen (dashed)" if applied else "best on short data (not applied)"),
                     fontsize=10)
    fig.tight_layout()
    fig.savefig(IMG_DIR / f"sweep_{mk}.png")
    plt.close(fig)
