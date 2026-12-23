"""每日監測引擎：指標燈號、模型狀態、關鍵價位、籌碼、警示、持股建議 → snapshot（給 README 使用）。"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from datetime import time as dtime

import numpy as np
import pandas as pd

from . import hedge as H
from . import portfolio as P
from . import strategy as S
from .backtest import market_inputs
from .config import TZ_NY, TZ_TW
from .config import STATE_DIR, load_selected

SIG_EMOJI = {"bull": "🟢", "bear": "🔴", "hot": "🟠", "cold": "🔵", "neutral": "⚪"}
SIG_TEXT = {"bull": "偏多", "bear": "偏空", "hot": "過熱", "cold": "超賣", "neutral": "中性"}


def _n(x, nd=0):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    return f"{x:,.{nd}f}"


def _p(x, nd=1, sign=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x * 100:+.{nd}f}%" if sign else f"{x * 100:.{nd}f}%"


def _g(row, k):
    v = row.get(k, np.nan)
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _ma_item(name, c, ma, slope, label_up, label_dn):
    if ma != ma:
        return None
    if c > ma and slope > 0:
        s, t = "bull", f"站上上揚{label_up}"
    elif c < ma and slope < 0:
        s, t = "bear", f"跌破下彎{label_dn}"
    elif c > ma:
        s, t = "neutral", f"站上{label_up}，但均線仍下彎"
    else:
        s, t = "neutral", f"跌破{label_dn}，但均線仍上揚"
    return {"name": name, "value": _n(ma, 0), "signal": s, "note": f"{t}（距離 {_p(c / ma - 1)}）"}


def indicator_checklist(f: pd.DataFrame, mk: str, th: dict, extra: dict) -> list[dict]:
    r, p = f.iloc[-1].to_dict(), f.iloc[-2].to_dict()
    c = _g(r, "close")
    items = []
    for name, ma, sl, lab in (("年線 MA200", "ma200", "slope200", "年線"), ("半年線 MA120", "ma120", "slope120", "半年線"),
                              ("季線 MA60", "ma60", "slope60", "季線"), ("月線 MA20", "ma20", "slope20", "月線")):
        it = _ma_item(name, c, _g(r, ma), _g(r, sl), lab, lab)
        if it:
            items.append(it)
    m5, m20, m60, m120 = (_g(r, k) for k in ("ma5", "ma20", "ma60", "ma120"))
    if m5 > m20 > m60 > m120:
        items.append({"name": "均線排列", "value": "5>20>60>120", "signal": "bull", "note": "多頭排列"})
    elif m5 < m20 < m60 < m120:
        items.append({"name": "均線排列", "value": "5<20<60<120", "signal": "bear", "note": "空頭排列"})
    else:
        items.append({"name": "均線排列", "value": "糾結", "signal": "neutral", "note": "均線糾結、方向未明"})

    dif, osc, posc = _g(r, "dif"), _g(r, "osc"), _g(p, "osc")
    if dif > 0 and osc > 0:
        s, t = "bull", "DIF 在零軸上、柱狀體為正"
    elif dif < 0 and osc < 0:
        s, t = "bear", "DIF 在零軸下、柱狀體為負"
    else:
        s, t = "neutral", "多空交界"
    if osc > 0 >= posc:
        t += "（今日柱狀體翻正 ↑）"
    elif osc < 0 <= posc:
        t += "（今日柱狀體翻負 ↓）"
    items.append({"name": "MACD (12,26,9)", "value": f"DIF {_n(dif, 1)} / 柱 {_n(osc, 1)}", "signal": s, "note": t})

    k, d, pk, pdd = _g(r, "k"), _g(r, "d"), _g(p, "k"), _g(p, "d")
    if k > 80:
        s, t = "hot", "高檔區（>80）"
    elif k < 20:
        s, t = "cold", "低檔超賣區（<20）"
    elif k > d:
        s, t = "bull", "K > D"
    else:
        s, t = "bear", "K < D"
    if k > d and pk <= pdd:
        t += "，今日黃金交叉 ↑"
    elif k < d and pk >= pdd:
        t += "，今日死亡交叉 ↓"
    items.append({"name": "KD (9)", "value": f"K {_n(k, 0)} / D {_n(d, 0)}", "signal": s, "note": t})

    rs = _g(r, "rsi")
    s, t = ("hot", "超買（>70）") if rs > 70 else ("cold", "超賣（<30）") if rs < 30 else \
        ("bull", "強勢區（50~70）") if rs >= 50 else ("bear", "弱勢區（30~50）")
    items.append({"name": "RSI (14)", "value": _n(rs, 0), "signal": s, "note": t})

    pb, bw = _g(r, "bb_pctb"), _g(r, "bb_bw")
    bw_q = f["bb_bw"].iloc[-250:].quantile(0.2) if f["bb_bw"].notna().sum() > 60 else np.nan
    if pb > 1:
        s, t = "hot", "突破布林上軌（過熱）"
    elif pb < 0:
        s, t = "cold", "跌破布林下軌（超賣）"
    elif pb > 0.8:
        s, t = "bull", "沿上軌走強"
    elif pb < 0.2:
        s, t = "bear", "貼近下軌偏弱"
    else:
        s, t = "neutral", "通道中段"
    if bw == bw and bw_q == bw_q and bw < bw_q:
        t += "；通道收斂（即將表態，留意突破方向）"
    items.append({"name": "布林通道 (20,2)", "value": f"%B {_n(pb, 2)}｜上 {_n(_g(r, 'bb_up'))}｜下 {_n(_g(r, 'bb_lo'))}",
                  "signal": s, "note": t})

    b20, q95, q05 = _g(r, "bias20"), _g(r, "bias20_q95"), _g(r, "bias20_q05")
    s = "hot" if b20 > q95 else "cold" if b20 < q05 else "neutral"
    t = "正乖離過大（葛蘭碧賣④區）" if s == "hot" else "負乖離過大（葛蘭碧買④區）" if s == "cold" else \
        f"正常範圍（歷史 5%~95%：{_p(q05)} ~ {_p(q95)}）"
    items.append({"name": "月線乖離率", "value": _p(b20), "signal": s, "note": t})
    b60 = _g(r, "bias60")
    lv = th.get("bias60_left", [0.1])
    s = "cold" if b60 <= -lv[0] else "bull" if b60 > 0.05 else "bear" if b60 < -0.03 else "neutral"
    items.append({"name": "季線乖離率", "value": _p(b60), "signal": s,
                  "note": f"左側分批門檻：{' / '.join(_p(-x, 0) for x in lv[:3])}"})
    dd = _g(r, "dd252")
    s = "bull" if dd > -0.05 else "cold" if dd <= -th.get("dd_left", [0.2])[0] else "bear" if dd < -0.10 else "neutral"
    items.append({"name": "距52週高點", "value": _p(dd), "signal": s,
                  "note": f"52週高 {_n(_g(r, 'high252'))}／低 {_n(_g(r, 'low252'))}"})
    dch20, dcl20 = _g(r, "dch20"), _g(r, "dcl20")
    if c > dch20:
        items.append({"name": "20日高低點", "value": f"{_n(dcl20)} ~ {_n(dch20)}", "signal": "bull", "note": "突破20日高點（壓力突破）"})
    elif c < dcl20:
        items.append({"name": "20日高低點", "value": f"{_n(dcl20)} ~ {_n(dch20)}", "signal": "bear", "note": "跌破20日低點（支撐跌破）"})
    else:
        items.append({"name": "20日高低點", "value": f"{_n(dcl20)} ~ {_n(dch20)}", "signal": "neutral", "note": "區間內整理"})
    vr, r1 = _g(r, "vol_ratio"), _g(r, "ret1")
    if vr == vr:
        if vr > 1.5:
            s, t = ("bull", "價漲量增") if r1 > 0 else ("bear", "價跌量增（賣壓湧現）")
        elif vr < 0.7:
            s, t = "neutral", "量縮觀望"
        else:
            s, t = "neutral", "量能正常"
        items.append({"name": "量能（對20日均量）", "value": f"{_n(vr, 2)} 倍", "signal": s, "note": t})
    vix = _g(r, "vix")
    if vix == vix:
        s, t = ("bull", "低波動、情緒穩定") if vix < 16 else ("neutral", "正常") if vix < 25 else \
            ("bear", "恐慌升溫") if vix < 35 else ("cold", "極度恐慌（左側參考）")
        items.append({"name": "VIX 恐慌指數", "value": _n(vix, 1), "signal": s,
                      "note": f"{t}；10日均 {_n(_g(r, 'vix_ma10'), 1)}"})

    if mk == "TW":
        items += _tw_chip_items(f)
    else:
        items += _us_risk_items(f, extra)
    return items


def _last_valid(s: pd.Series):
    s = s.dropna()
    return (float(s.iloc[-1]), s.index[-1].strftime("%m/%d")) if len(s) else (np.nan, "—")


def _tw_chip_items(f: pd.DataFrame) -> list[dict]:
    items = []
    fn, fd = _last_valid(f["foreign_net"])
    f5 = f["foreign_net"].dropna().iloc[-5:].sum() if f["foreign_net"].notna().any() else np.nan
    if fn == fn:
        s = "bull" if f5 > 0 else "bear"
        items.append({"name": "外資現貨買賣超", "value": f"{_n(fn, 1)} 億（{fd}）", "signal": s,
                      "note": f"近5筆合計 {_n(f5, 0)} 億"})
    tn, td = _last_valid(f["trust_net"])
    t5 = f["trust_net"].dropna().iloc[-5:].sum() if f["trust_net"].notna().any() else np.nan
    if tn == tn:
        items.append({"name": "投信買賣超", "value": f"{_n(tn, 1)} 億（{td}）", "signal": "bull" if t5 > 0 else "bear",
                      "note": f"近5筆合計 {_n(t5, 0)} 億"})
    dn, dd = _last_valid(f["dealer_net"])
    if dn == dn:
        items.append({"name": "自營商買賣超", "value": f"{_n(dn, 1)} 億（{dd}）", "signal": "bull" if dn > 0 else "bear",
                      "note": "含自行買賣＋避險"})
    oi, od = _last_valid(f["fut_foreign_oi"])
    if oi == oi:
        ch = f["fut_foreign_oi"].dropna()
        chg = ch.iloc[-1] - ch.iloc[-6] if len(ch) >= 6 else np.nan
        if oi < -30000:
            s, t = "bear", "外資大量淨空單（避險/看空）"
        elif oi > 0:
            s, t = "bull", "外資淨多單"
        else:
            s, t = "neutral", "外資小幅淨空"
        if chg == chg:
            t += f"；5日變化 {chg:+,.0f} 口" + ("（空單回補）" if chg > 3000 else "（空單增加）" if chg < -3000 else "")
        items.append({"name": "外資台指期淨未平倉", "value": f"{oi:+,.0f} 口（{od}）", "signal": s, "note": t})
    mb, md = _last_valid(f["margin_bal"])
    if mb == mb:
        mc = _g(f.iloc[-1].to_dict(), "margin_chg10")
        c20 = _g(f.iloc[-1].to_dict(), "ret20")
        if mc == mc and mc < -0.05:
            s, t = "cold", "融資大減（斷頭/去槓桿，常見於底部）"
        elif mc == mc and mc > 0.03 and c20 < 0:
            s, t = "bear", "指數跌、融資增（散戶接刀，籌碼凌亂）"
        else:
            s, t = "neutral", "融資變化不大"
        items.append({"name": "融資餘額", "value": f"{_n(mb, 0)} 億（{md}）", "signal": s,
                      "note": f"10日變化 {_p(mc)}；{t}"})
    if not items:
        items.append({"name": "籌碼資料", "value": "—", "signal": "neutral",
                      "note": "尚未取得（GitHub Actions 首次執行時會自動下載）"})
    return items


def _us_risk_items(f: pd.DataFrame, extra: dict) -> list[dict]:
    items = []
    v3 = extra.get("vix3m")
    vix = f["vix"]
    if v3 is not None and len(v3):
        ratio = (vix / v3.reindex(f.index).ffill(limit=3)).dropna()
        if len(ratio):
            x = float(ratio.iloc[-1])
            s, t = ("bear", "逆價差：短期恐慌高於長期（風險升高）") if x > 1 else \
                ("bull", "正價差：市場情緒正常") if x < 0.92 else ("neutral", "接近平坦")
            items.append({"name": "VIX 期限結構 (VIX/VIX3M)", "value": _n(x, 2), "signal": s, "note": t})
    hy = extra.get("hy")
    if hy is not None and len(hy) > 25:
        lvl, chg = float(hy.iloc[-1]), float(hy.iloc[-1] - hy.iloc[-21])
        s, t = ("bear", "信用利差快速擴大（資金避險）") if chg > 0.6 else ("bull", "信用利差收斂") if chg < -0.3 else \
            ("neutral", "信用市場平穩")
        items.append({"name": "美國高收益債利差", "value": f"{lvl:.2f}%", "signal": s, "note": f"{t}；20日變化 {chg:+.2f}"})
    spx = extra.get("spx")
    if spx is not None and len(spx) > 60:
        rs = (f["close"] / spx.reindex(f.index).ffill()).dropna()
        if len(rs) > 60:
            ma = rs.rolling(50).mean()
            x, m = float(rs.iloc[-1]), float(ma.iloc[-1])
            items.append({"name": "費半相對 S&P500", "value": _p(x / m - 1), "signal": "bull" if x > m else "bear",
                          "note": "費半強於大盤（資金偏好半導體）" if x > m else "費半弱於大盤（資金撤出半導體）"})
    mu = extra.get("mu")
    if mu is not None and len(mu) > 60:
        c = mu["Close"]
        m60 = c.rolling(60).mean()
        m200 = c.rolling(200, min_periods=120).mean()
        x = float(c.iloc[-1])
        s = "bull" if x > m60.iloc[-1] and (m200.iloc[-1] != m200.iloc[-1] or x > m200.iloc[-1]) else \
            "bear" if x < m60.iloc[-1] else "neutral"
        items.append({"name": "美光 MU（MUU 標的）", "value": _n(x, 2), "signal": s,
                      "note": f"季線 {_n(m60.iloc[-1], 1)}｜年線 {_n(m200.iloc[-1], 1)}"})
    return items


def ma_turn_price(close: pd.Series, n: int, k: int) -> float:
    """下次收盤至少要多少，均線 MA(n) 才會高於 k 天前（＝均線翻揚）。"""
    c = close.to_numpy(dtype=float)
    t = len(c) - 1
    if t + 2 - n - k < 0:
        return np.nan
    lhs_known = c[t + 2 - n: t + 1].sum()
    rhs = c[t + 2 - n - k: t + 2 - k].sum()
    return float(rhs - lhs_known)


def _ck(ok: bool) -> str:
    return "✅" if ok else "⬜"


GRANVILLE_NAMES = {
    "buy1": "買① 均線翻揚＋突破", "buy2": "買② 假跌破（均線仍上揚）", "buy3": "買③ 回測均線不破",
    "buy4": "買④ 負乖離過大", "sell1": "賣① 均線下彎＋跌破", "sell2": "賣② 假突破（均線仍下彎）",
    "sell3": "賣③ 反彈均線不過", "sell4": "賣④ 正乖離過大",
}


def granville_status(f: pd.DataFrame) -> list[dict]:
    out = []
    for ma in ("g20", "g60"):
        for k, name in GRANVILLE_NAMES.items():
            col = f"{ma}_{k}"
            today = bool(f[col].iloc[-1])
            recent = f[col].iloc[-5:]
            last = recent[recent].index[-1].strftime("%m/%d") if recent.any() else None
            out.append({"ma": "月線" if ma == "g20" else "季線", "rule": k, "name": name, "today": today,
                        "recent": last, "side": "buy" if k.startswith("buy") else "sell"})
    return out


def key_levels(f: pd.DataFrame, combo: dict, st: dict, th: dict, act: S.ActionCfg) -> list[dict]:
    r = f.iloc[-1].to_dict()
    c = _g(r, "close")
    mode = int(st["mode"][-1])
    ln, rn, tr = int(st["left_n"][-1]), int(st["right_n"][-1]), float(st["trimmed"][-1])
    L = []

    def add(kind, price, label, action):
        if price is None or price != price:
            L.append({"kind": kind, "price": None, "label": label, "action": action, "dist": None})
        else:
            L.append({"kind": kind, "price": float(price), "label": label, "action": action, "dist": float(price / c - 1)})

    R = combo["regime"]
    reg_price = {"ma200": _g(r, "ma200"), "ma120": _g(r, "ma120"), "granville60": min(_g(r, "ma60"), _g(r, "ma20")),
                 "ma20_60": _g(r, "ma60"), "drawdown": _g(r, "high252") * (1 - th["dd_exit"]),
                 "macd60": _g(r, "ma60")}[R]
    reg_name = {"ma200": "年線", "ma120": "半年線", "granville60": "季線/月線", "ma20_60": "季線",
                "drawdown": f"52週高點回檔 {th['dd_exit']:.0%}", "macd60": "季線（且 MACD 在零軸下）"}[R]
    if mode == S.BULL:
        add("exit", reg_price, f"轉空頭出場線：跌破{reg_name}", "全數出場 → 轉為空頭防守")
        cr = combo["crash"]
        lv = []
        if cr in ("sigma", "sigma_drop"):
            lv.append(c * (1 - th["sigma_k"] * _g(r, "vol60")))
        if cr in ("drop5d", "sigma_drop", "vix"):
            lv.append(float(f["close"].iloc[-5]) * (1 - th["drop5d"]))
        if lv:
            add("crash", max(lv), "黑天鵝警戒：下次收盤跌破此價", "急跌出場（先保命，等底部確認）")
        if cr == "vix":
            add("crash", None, f"VIX ≥ {th.get('vix_crash', 30)} 且較20日均暴增30%（目前 {_n(_g(r, 'vix'), 1)}）", "急跌出場")
        trim = combo["trim"]
        tstep = S.trim_step_of(combo, act)
        if trim != "none" and tr + tstep <= combo.get("max_trim", 0.15) + 1e-9:
            tp = {"boll_rsi": _g(r, "bb_up"), "granville4": _g(r, "ma20") * (1 + _g(r, "bias20_q95")),
                  "kd_high": None, "any": min(_g(r, "bb_up"), _g(r, "ma20") * (1 + _g(r, "bias20_q95")))}[trim]
            lab = {"boll_rsi": "高檔調節：站上布林上軌且 RSI>70", "granville4": "高檔調節：月線正乖離過大（葛蘭碧賣④）",
                   "kd_high": f"高檔調節：KD>80 死亡交叉（目前 K {_n(_g(r, 'k'))}）", "any": "高檔調節：任一過熱訊號"}[trim]
            add("trim", tp, lab, f"賣出 {S.fmt_pct(tstep)}")
        if tr > 0:
            add("rebuy", _g(r, "ma20") if combo["rebuy"] == "ma20" else _g(r, "ma60"),
                "拉回買回：回測" + ("月線" if combo["rebuy"] == "ma20" else "季線") + "不破", f"買回已調節的 {tr:.0%}")
    else:
        bull_p = {"ma200": _g(r, "ma200"), "ma120": _g(r, "ma120"), "granville60": max(_g(r, "ma60"), _g(r, "ma20")),
                  "ma20_60": max(_g(r, "ma20"), _g(r, "ma60")),
                  "drawdown": max(_g(r, "ma60"), _g(r, "high252") * (1 - th["dd_exit"] / 2)),
                  "macd60": _g(r, "ma60")}[R]
        bull_conds = {
            "ma200": [f"{_ck(_g(r, 'close') > _g(r, 'ma200'))} 連2日站上年線", f"{_ck(_g(r, 'slope200') > 0)} 年線上揚"],
            "ma120": [f"{_ck(_g(r, 'close') > _g(r, 'ma120'))} 連2日站上半年線", f"{_ck(_g(r, 'slope120') > 0)} 半年線上揚"],
            "granville60": [f"{_ck(_g(r, 'close') > _g(r, 'ma60'))} 站上季線", f"{_ck(_g(r, 'ma20') > _g(r, 'ma60'))} 月線>季線",
                            f"{_ck(_g(r, 'slope60') > 0)} 季線上揚"],
            "ma20_60": [f"{_ck(_g(r, 'ma20') > _g(r, 'ma60'))} 月線>季線（黃金交叉）", f"{_ck(_g(r, 'close') > _g(r, 'ma20'))} 站上月線"],
            "drawdown": [f"{_ck(_g(r, 'close') > _g(r, 'ma60'))} 站上季線", f"{_ck(_g(r, 'slope60') > 0)} 季線上揚",
                         f"{_ck(_g(r, 'dd252') > -th['dd_exit'] / 2)} 回檔收斂到 {th['dd_exit'] / 2:.0%} 內"],
            "macd60": [f"{_ck(_g(r, 'dif') > 0)} DIF>0", f"{_ck(_g(r, 'close') > _g(r, 'ma60'))} 站上季線",
                       f"{_ck(_g(r, 'slope60') > 0)} 季線上揚"],
        }[R]
        add("bull", bull_p, "多頭確認：" + "、".join(bull_conds), "回補滿倉 100%")
        deploy = 1.0 - float(combo.get("exit_level", 0.0) or 0.0)
        buy_l = f"買進 {S.fmt_pct(S.left_share_of(combo, act) * deploy / act.left_steps)}"
        buy_r = f"買進 {S.fmt_pct(S.right_share_of(combo, act) * deploy / act.right_steps)}"
        if ln < act.left_steps:
            Lr = combo["left"]
            lthr = S.left_thresholds(combo, th)
            lsp = S.left_spacing_of(combo, th)
            lpx_now = float(st["left_px"][-1]) if "left_px" in st else np.nan
            space_txt = (f"，且收盤 ≤ {_n(lpx_now * (1 - lsp))}（比上一批再低 {S.fmt_pct(lsp)}）"
                         if ln > 0 and lpx_now == lpx_now else "")
            if Lr == "bias60":
                add("left", _g(r, "ma60") * (1 - lthr[ln]),
                    f"左側第{ln + 1}批：季線負乖離 {S.fmt_pct(lthr[ln])}", buy_l)
            elif Lr == "dd":
                add("left", _g(r, "high252") * (1 - lthr[ln]),
                    f"左側第{ln + 1}批：距52週高點回檔 {S.fmt_pct(lthr[ln])}", buy_l)
            elif Lr == "boll_lower":
                add("left", _g(r, "bb_lo"), f"左側第{ln + 1}批：跌破布林下軌後收回{space_txt}", buy_l)
            elif Lr == "granville4":
                add("left", _g(r, "ma60") * (1 + _g(r, "bias60_q05")), f"左側第{ln + 1}批：季線負乖離過大（葛蘭碧買④）{space_txt}", buy_l)
            elif Lr == "rsi_kd":
                add("left", None, f"左側第{ln + 1}批：RSI<30 且 KD<30 黃金交叉（目前 RSI {_n(_g(r, 'rsi'))}、K {_n(_g(r, 'k'))}）{space_txt}", buy_l)
            elif Lr == "vix_fear":
                add("left", None, f"左側第{ln + 1}批：VIX 衝上 35 後回落 15%（目前 VIX {_n(_g(r, 'vix'), 1)}）{space_txt}", buy_l)
        lpx = float(st["left_px"][-1]) if "left_px" in st else np.nan
        if combo.get("left_stop") and ln > 0 and lpx == lpx:
            stop_p = lpx * (1 - th.get("left_stop", 0.2))
            add("lstop", stop_p, f"左側停損：收盤跌破（最後一批 {_n(lpx)} 再跌 {th.get('left_stop', 0.2):.0%}）",
                "左側部位出場")
        if rn > 0:
            # 右側停損（與 strategy.build_signals 的 right_fail 一致：收盤 < 月線×0.97 且 MACD 柱 < 0；空頭中黑天鵝急跌也會觸發）
            r_out = S.right_share_of(combo, act) * deploy / act.right_steps * rn
            ma20_, osc_, v60 = _g(r, "ma20"), _g(r, "osc"), _g(r, "vol60")
            alt = []
            if combo["crash"] in ("sigma", "sigma_drop") and v60 == v60:
                alt.append(f"單日跌 ≥ {th['sigma_k'] * v60:.1%}")
            if combo["crash"] in ("drop5d", "sigma_drop", "vix"):
                alt.append(f"5 日跌 ≥ {th['drop5d']:.0%}")
            alt_txt = f"；或黑天鵝急跌（{'、'.join(alt)}）" if alt else ""
            add("rstop", ma20_ * 0.97,
                f"右側停損（且 MACD 柱為負）：收盤跌破月線×0.97、{_ck(osc_ < 0)} MACD 柱為負（目前 {_n(osc_, 1)}）{alt_txt}",
                f"右側部位出場 −{S.fmt_pct(r_out)}")
        if rn < act.right_steps:
            Rr = combo["right"]
            ma20, ma60, osc = _g(r, "ma20"), _g(r, "ma60"), _g(r, "osc")
            turn20 = ma_turn_price(f["close"], 20, 5)
            if rn == 0:
                if Rr in ("ma20_macd", "granville1"):
                    need = max(ma20, turn20 if turn20 == turn20 else ma20)
                    conds = [f"{_ck(c > ma20)} 收盤站上月線 {_n(ma20)}",
                             f"{_ck(_g(r, 'slope20') > 0)} 月線翻揚（下次收盤需 > {_n(turn20)}）"]
                    if Rr == "ma20_macd":
                        conds.append(f"{_ck(osc > 0)} MACD 柱翻正（目前 {_n(osc, 1)}）")
                    p_, lab = need, "右側第1批（V轉）：" + "、".join(conds)
                else:
                    p_, lab = _g(r, "dch20"), f"右側第1批：收盤突破20日高點 {_n(_g(r, 'dch20'))}（壓力突破）"
            else:
                if Rr == "donchian":
                    p_, lab = _g(r, "dch55"), f"右側第2批：收盤突破55日高點 {_n(_g(r, 'dch55'))}"
                else:
                    p_, lab = ma60, f"右側第2批：{_ck(c > ma60)} 收盤站上季線 {_n(ma60)}"
            add("right", p_, lab, buy_r)
    # 觸發前／後的模型目標部位（與 strategy.run_state_machine 相同算法）→ 用來估算「下一步」要買賣幾張／幾股
    exit_level = float(combo.get("exit_level", 0.0) or 0.0)
    dep = 1.0 - exit_level
    l_step = S.left_share_of(combo, act) * dep / act.left_steps
    r_step = S.right_share_of(combo, act) * dep / act.right_steps
    now_t = (1.0 - tr) if mode == S.BULL else min(1.0, exit_level + ln * l_step + rn * r_step)
    after_of = {"exit": exit_level, "crash": exit_level, "rebuy": 1.0, "bull": 1.0,
                "trim": max(0.0, 1.0 - tr - S.trim_step_of(combo, act)),
                "left": min(1.0, exit_level + (ln + 1) * l_step + rn * r_step),
                "right": min(1.0, exit_level + ln * l_step + (rn + 1) * r_step),
                "lstop": min(1.0, exit_level + rn * r_step), "rstop": min(1.0, exit_level + ln * l_step)}
    for x in L:
        x["before"], x["after"] = now_t, after_of.get(x["kind"])
    L.sort(key=lambda x: -(x["price"] if x["price"] is not None else -1))
    return L


def market_status(mode: int, target: float, ln: int, rn: int, tr: float, today: list[dict], combo: dict) -> dict:
    kinds = {e["kind"] for e in today}
    if "crash_exit" in kinds:
        return {"emoji": "🚨", "color": "red", "title": "黑天鵝警報・出場", "alert": "CAUTION"}
    if "bear_exit" in kinds:
        return {"emoji": "🔻", "color": "red", "title": "轉空頭・出場", "alert": "CAUTION"}
    if mode == S.BULL:
        if "trim" in kinds:
            return {"emoji": "🟠", "color": "orange", "title": f"多頭過熱・調節 {S.fmt_pct(S.trim_step_of(combo))}", "alert": "WARNING"}
        if tr > 0:
            return {"emoji": "🟡", "color": "yellow", "title": f"多頭・已高檔調節 {tr:.0%}", "alert": "TIP"}
        return {"emoji": "🟢", "color": "green", "title": "多頭續抱", "alert": "TIP"}
    if ln == 0 and rn == 0:
        return {"emoji": "🔴", "color": "red", "title": "空頭防守・空手等待", "alert": "CAUTION"}
    if rn > 0:
        return {"emoji": "🟠", "color": "orange", "title": f"空頭轉折・右側 {rn}/2 批、左側 {ln}/3 批", "alert": "WARNING"}
    return {"emoji": "🔵", "color": "blue", "title": f"空頭摸底中・左側 {ln}/3 批", "alert": "WARNING"}


def warnings_for(mk: str, f: pd.DataFrame, levels: list[dict], m: dict, extra: dict) -> list[dict]:
    r = f.iloc[-1].to_dict()
    w = []
    vol = _g(r, "vol60") * math.sqrt(252)
    lim = 0.30 if mk == "TW" else 0.45
    if vol == vol and vol > lim:
        lev = m["proxy"]["leverage"]
        w.append({"level": "WARNING", "text": f"波動劇烈（{m['index_name']}年化波動 {vol:.0%}）：{lev} 倍槓桿 ETF 在震盪盤會快速耗損，部位寧小勿大。"})
    for lv in levels:
        if lv["price"] and lv["kind"] in ("exit", "crash", "lstop", "rstop") and lv["dist"] is not None and -0.025 < lv["dist"] < 0:
            w.append({"level": "CAUTION", "text": f"距離「{lv['label'].split('：')[0]}」僅 {lv['dist']:+.1%}（{lv['price']:,.0f}），隨時可能觸發出場。"})
        if lv["price"] and lv["kind"] in ("right", "bull") and lv["dist"] is not None and lv["dist"] <= 0:
            w.append({"level": "IMPORTANT", "text": f"「{lv['label'].split('：')[0]}」價格條件已達成：下次收盤若維持在 {lv['price']:,.0f} 之上且其餘條件成立，就會觸發 → {lv['action']}。"})
        elif lv["price"] and lv["kind"] in ("left", "right", "bull", "trim") and lv["dist"] is not None and abs(lv["dist"]) < 0.02:
            w.append({"level": "NOTE", "text": f"接近「{lv['label'].split('：')[0]}」（{lv['price']:,.0f}，{lv['dist']:+.1%}），請留意收盤是否確認。"})
    vix = _g(r, "vix")
    if vix == vix and vix >= 25:
        w.append({"level": "WARNING", "text": f"VIX {vix:.1f} 偏高，全球市場恐慌升溫，隔夜跳空風險大。"})
    if mk == "TW":
        oi = f["fut_foreign_oi"].dropna()
        if len(oi) and oi.iloc[-1] < -30000:
            w.append({"level": "WARNING", "text": f"外資台指期淨空單 {oi.iloc[-1]:,.0f} 口（{oi.index[-1]:%m/%d}），外資偏空或大量避險，反彈易受壓。"})
        fn = f["foreign_net"].dropna()
        if len(fn) >= 3 and fn.iloc[-3:].sum() < -300:
            w.append({"level": "WARNING", "text": f"外資近 3 筆現貨合計賣超 {fn.iloc[-3:].sum():,.0f} 億，留意提款壓力。"})
    if mk == "US":
        mu = extra.get("mu")
        if mu is not None and len(mu) > 60:
            c = mu["Close"]
            mu_bear = c.iloc[-1] < c.rolling(60).mean().iloc[-1]
            sox_bull = _g(r, "close") > _g(r, "ma60")
            if mu_bear and sox_bull:
                w.append({"level": "NOTE", "text": "美光 MU 弱於費半（MU 在季線下、費半在季線上）：MUU 表現可能落後 SOXL。"})
            elif not mu_bear and not sox_bull:
                w.append({"level": "NOTE", "text": "美光 MU 強於費半（MU 站上季線、費半跌破季線）：MUU 相對抗跌。"})
    last = f.index[-1]
    if (pd.Timestamp(date.today()) - last).days > 5:
        w.append({"level": "NOTE", "text": f"資料最後日期 {last:%Y-%m-%d}，可能是假日或資料源延遲。"})
    return w


WEEKDAY = "一二三四五六日"
SESSION = {"TW": (TZ_TW, dtime(9, 0), dtime(13, 30)), "US": (TZ_NY, dtime(9, 30), dtime(16, 0))}


def next_session(mk: str, last, now: datetime | None = None) -> dict:
    """收盤訊號日 last 之後的「下一個交易時段」＝操作日（只跳過週末；已經過去的休市日會自動順延）。"""
    tz, t0, t1 = SESSION.get(mk, SESSION["TW"])
    now = now or datetime.now(TZ_TW)
    d = pd.Timestamp(last).date()
    for _ in range(10):
        d += timedelta(days=1)
        while d.weekday() >= 5:
            d += timedelta(days=1)
        start = datetime.combine(d, t0, tzinfo=tz)
        end = datetime.combine(d, t1, tzinfo=tz)
        if now <= end:  # 還沒收盤（盤前或盤中）→ 就是這個時段
            break
        if (now - end).days > 10:  # 資料太舊（不是休市），不要一路往後推
            break
    state = "open" if start <= now <= end else ("upcoming" if now < start else "past")
    wd = WEEKDAY[d.weekday()]
    if mk == "US":
        s_tw, e_tw = start.astimezone(TZ_TW), end.astimezone(TZ_TW)
        text = f"台北 {s_tw:%m/%d}（{WEEKDAY[s_tw.weekday()]}）{s_tw:%H:%M}～隔天 {e_tw:%H:%M} 美股盤中"
        short = f"{d:%m/%d}（美東週{wd}）"
    else:
        text = f"{d:%m/%d}（{wd}）台股日盤 09:00～13:30"
        short = f"{d:%m/%d}（{wd}）"
    return {"date": d.isoformat(), "short": short, "text": text, "state": state}


def live_preview(settings: dict, mk: str, data: dict, combo: dict, th: dict, act: S.ActionCfg,
                 f_conf: pd.DataFrame) -> dict | None:
    """盤中預警：把今天尚未收盤的K棒暫時當成收盤，看看「如果現在就收盤」會不會觸發新訊號（不改變今天的建議）。"""
    lb = data["markets"][mk].get("live")
    if lb is None or getattr(lb, "empty", True) or f_conf is None or f_conf.empty:
        return None
    px = pd.concat([data["markets"][mk]["index"], lb])
    px = px[~px.index.duplicated(keep="last")].sort_index()
    d2 = dict(data)
    d2["markets"] = dict(data["markets"])
    d2["markets"][mk] = dict(data["markets"][mk], index=px)
    f2 = market_inputs(settings, mk, d2)["f"]
    if len(f2) <= len(f_conf):
        return None
    st2 = S.run_strategy(f2, combo, th, act)
    n2 = len(f2)
    price, prev = float(f2["close"].iloc[-1]), float(f_conf["close"].iloc[-1])
    if price != price:
        return None
    evs = [e for e in st2["events"] if e["i"] == n2 - 1]
    return {"date": f2.index[-1].strftime("%Y-%m-%d"), "price": price,
            "chg_pct": (price / prev - 1) if prev else float("nan"),
            "time": datetime.now(TZ_TW).strftime("%m/%d %H:%M"),
            "events": [{"kind": e["kind"], "label": e["label"], "before": e["before"], "after": e["after"]} for e in evs],
            "target": float(st2["target"][-1])}


def _live_warnings(m: dict, live: dict | None) -> list[dict]:
    if not live or not live["events"]:
        return []
    head = f"盤中（台北 {live['time']} 擷取）{m['index_name']} {live['price']:,.0f}（{live['chg_pct']:+.2%}）"
    out = []
    for e in live["events"]:
        if e["kind"] in ("crash_exit", "bear_exit"):
            out.append({"level": "CAUTION", "text": f"{head} 已達「{e['label']}」條件：若收盤確認，下一個交易日出場；"
                                                    "依「黑天鵝盡早出場」的原則，也可以在收盤前先減碼。"})
        else:
            out.append({"level": "IMPORTANT", "text": f"{head} 已達「{e['label']}」條件：要等收盤確認才算數，確認後下一個交易日操作。"})
    return out


def analyze_market(settings: dict, mk: str, data: dict, selected: dict, act: S.ActionCfg) -> dict:
    m = settings["markets"][mk]
    inp = market_inputs(settings, mk, data)
    f = inp["f"]
    sel = selected.get(mk, {})
    combo = dict(S.DEFAULT_COMBO, **(sel.get("combo") or {}))
    st = S.run_strategy(f, combo, inp["th"], act)
    n = len(f)
    mode, target = int(st["mode"][-1]), float(st["target"][-1])
    ln, rn, tr = int(st["left_n"][-1]), int(st["right_n"][-1]), float(st["trimmed"][-1])
    today = [e for e in st["events"] if e["i"] == n - 1]
    nxt = next_session(mk, f.index[-1])
    for e in st["events"]:
        e["date"] = f.index[e["i"]].strftime("%Y-%m-%d")  # 訊號日：收盤確認訊號的那一天
        # 操作日：下一個交易日（回測以這天收盤價成交）；最新訊號的操作日還沒到 → None
        e["exec_date"] = f.index[e["i"] + 1].strftime("%Y-%m-%d") if e["i"] + 1 < n else None
        e["index_close"] = float(f["close"].iloc[e["i"]])
    # 近幾個交易日的「賣出訊號」（目標部位下降）：hold 模式用來提示賣出，記錄賣出後就不再提示
    win = max(1, int((settings.get("action") or {}).get("sell_alert_days", 3)))
    recent_sells = []
    for e in st["events"]:
        b, a = e["before"], e["after"]
        if e["i"] >= n - win and b == b and a is not None and a == a and a < b - 1e-9:
            recent_sells.append({"date": e["date"], "kind": e["kind"], "label": e["label"],
                                 "before": float(b), "after": float(a), "exec_date": e["exec_date"]})
    try:
        live = live_preview(settings, mk, data, combo, inp["th"], act, f)
    except Exception as ex:  # noqa: BLE001 — 盤中預警失敗不影響收盤訊號
        live = None
        print(f"⚠️ {mk} 盤中預警計算失敗：{ex}")
    g = data["extra"].get("^GSPC")
    extra = {"vix3m": data.get("vix3m"), "hy": data.get("hy"),
             "spx": g["Close"] if isinstance(g, pd.DataFrame) and not g.empty else None,
             "mu": data["assets"].get("MU")}
    th_eff = dict(inp["th"])
    if combo["left"] in S.STEP_LEFTS:
        th_eff["bias60_left" if combo["left"] == "bias60" else "dd_left"] = S.left_thresholds(combo, inp["th"])[:act.left_steps]
    levels = key_levels(f, combo, st, inp["th"], act)
    checklist = indicator_checklist(f, mk, th_eff, extra)
    nb = sum(1 for x in checklist if x["signal"] in ("bull",))
    ns = sum(1 for x in checklist if x["signal"] in ("bear",))
    status = market_status(mode, target, ln, rn, tr, today, combo)
    r = f.iloc[-1]
    last_def = next((e for e in reversed(st["events"]) if e["kind"] in ("crash_exit", "bear_exit")), None)
    last_bull = next((e for e in reversed(st["events"]) if e["kind"] == "bull_reentry"), None)
    return {
        "market": mk, "name": m["name"], "flag": m.get("flag", ""), "index_symbol": m["index"],
        "index_name": m["index_name"], "date": f.index[-1].strftime("%Y-%m-%d"),
        "close": float(r["close"]), "chg": float(r["close"] - f["close"].iloc[-2]), "chg_pct": float(r["ret1"]),
        "ret5": float(r["ret5"]), "ret20": float(r["ret20"]),
        "mode": "BULL" if mode == S.BULL else "DEF", "target": target, "left_n": ln, "right_n": rn, "trimmed": tr,
        "status": status, "combo": combo, "combo_desc": S.describe_combo(combo, inp["th"], act.left_steps, act),
        "combo_source": sel.get("source", "default"), "combo_selected_at": sel.get("selected_at"),
        "today_events": [{k: v for k, v in e.items() if k != "i"} for e in today],
        "recent_sells": recent_sells,
        "events": [{k: v for k, v in e.items() if k != "i"} for e in st["events"][-15:]],
        "last_defense_event": {k: v for k, v in last_def.items() if k != "i"} if last_def else None,
        "last_bull_event": {k: v for k, v in last_bull.items() if k != "i"} if last_bull else None,
        "levels": levels, "checklist": checklist, "bull_count": nb, "bear_count": ns,
        "granville": granville_status(f), "warnings": _live_warnings(m, live) + warnings_for(mk, f, levels, m, extra),
        "next_session": nxt, "live": live,
        "proxy": m["proxy"]["symbol"],
        "_f": f, "_state": st,
    }


def analyze(settings: dict, data: dict, tx: pd.DataFrame | None = None, asof: date | None = None) -> dict:
    act = S.ActionCfg.from_settings(settings)
    selected = load_selected()
    markets = {}
    for mk in settings["markets"]:
        px = data["markets"][mk]["index"]
        if px is None or len(px) < 260:
            continue
        markets[mk] = analyze_market(settings, mk, data, selected, act)
    tx = P.parse_transactions(None) if tx is None else tx
    book = P.build_book(tx, settings, asof)
    prices = {code: P.last_price(data["assets"].get(code)) for code in settings["holdings"]}
    fx = float(data["fx"].iloc[-1]) if data.get("fx") is not None and len(data["fx"]) else 32.0
    val = P.valuation(book, settings, prices, fx)
    fcfg = settings.get("futures") or {}
    hm = str(fcfg.get("market", "TW"))
    fut, extra_cash = None, {}
    if H.enabled_for(settings, hm) and hm in markets:
        fut = P.futures_valuation(book, settings, markets[hm]["close"])
        extra_cash[fcfg.get("cash_account", "CASH_TW")] = fut["unrealized"]
    sugg = P.suggestions(book, settings, prices, markets, extra_cash=extra_cash)
    try:  # 「下一步」每個價位觸發後要買賣幾張／幾股（失敗只少顯示張數，不影響其他看板）
        P.step_trades(book, settings, prices, markets, extra_cash=extra_cash)
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 下一步張數估算失敗：{type(e).__name__}: {e}")
    hedge = None
    if fut is not None:
        try:
            hedge = _live_hedge(settings, markets[hm], book, prices, sugg, fut, act, data, asof)
        except Exception as e:  # noqa: BLE001 — 避險建議失敗不影響其他看板
            import traceback
            traceback.print_exc()
            hedge = {"enabled": True, "error": f"{type(e).__name__}: {e}"}
    vests = P.upcoming_vests(settings, asof)
    total_twd = float(np.nansum(val["value_twd"])) + sum(
        v * (fx if settings["cash_accounts"].get(a, {}).get("currency") == "USD" else 1.0) for a, v in book.cash.items())
    if fut is not None:
        total_twd += fut["unrealized"]
    return {"markets": markets, "book": book, "valuation": val, "suggestions": sugg, "prices": prices, "fx": fx,
            "vests": vests, "total_twd": total_twd, "status": data.get("status", []),
            "asof": data.get("asof"), "hedge": hedge}


def _live_hedge(settings: dict, m: dict, book, prices: dict, sugg: list[dict], fut: dict, act: S.ActionCfg,
                data: dict, asof) -> dict:
    """執行今日現貨建議後的 00685L 市值與現金 → 期貨空單建議。"""
    hm = m["market"]
    acct = (settings.get("futures") or {}).get("cash_account", "CASH_TW")
    codes = [c for c, h in settings["holdings"].items() if h.get("market") == hm and not h.get("sell_only")]
    cash_after = float(book.cash.get(acct, 0.0)) + fut["unrealized"]
    spot_now = spot_after = 0.0
    for c in codes:
        px = prices.get(c, (np.nan,))[0]
        sh = book.positions[c].shares if c in book.positions else 0.0
        if px != px:
            continue
        spot_now += sh * px
        s = next((x for x in sugg if x["code"] == c), None)
        if s and s["action"] == "SELL":
            sh -= s["qty"]
            cash_after += s["qty"] * px
        elif s and s["action"] == "BUY":
            sh += s["qty"]
            cash_after -= s["qty"] * px
        spot_after += sh * px
    today = asof or datetime.now(TZ_TW).date()
    margins = (data.get("futures_margin") or {}).get("contracts")
    out = H.live(settings, m["_f"], m["_state"], m["combo"], act, spot_after, cash_after, fut["open"], today, margins)
    fm = data.get("futures_margin") or {}
    src = (f"期交所 {fm['date']} 公告" if fm.get("date") and margins else
           "期交所 2026/08/12 公告，settings.yaml 預設值；GitHub 執行時會自動更新")
    out.update({"positions": fut["rows"], "unrealized": fut["unrealized"], "spot_now": spot_now, "margin_date": src})
    return out


def save_snapshot(snap: dict) -> None:
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, list):
            return [clean(x) for x in o]
        if isinstance(o, (np.floating, float)):
            return None if (o != o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, pd.DataFrame):
            return json.loads(o.to_json(orient="records", date_format="iso", force_ascii=False))
        if isinstance(o, P.Book):
            return {"cash": o.cash, "external_in": o.external_in, "notes": o.notes}
        if hasattr(o, "isoformat"):
            return o.isoformat()
        return o
    with open(STATE_DIR / "snapshot.json", "w", encoding="utf-8") as fh:
        json.dump(clean(snap), fh, ensure_ascii=False, indent=1)
