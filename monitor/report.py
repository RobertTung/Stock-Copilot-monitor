"""產生 README.md（GitHub 首頁即時看板）與圖表。"""
from __future__ import annotations

import math
from datetime import datetime
from urllib.parse import quote

import numpy as np
import pandas as pd

from . import strategy as S
from .config import IMG_DIR, ROOT, TZ_TW

ALERT_ORDER = {"CAUTION": 0, "WARNING": 1, "IMPORTANT": 2, "NOTE": 3, "TIP": 4}
COLOR_HEX = {"green": "2E7D32", "yellow": "F9A825", "orange": "EF6C00", "red": "C62828", "blue": "1565C0"}
SIG = {"bull": "🟢", "bear": "🔴", "hot": "🟠", "cold": "🔵", "neutral": "⚪"}
KIND_ICON = {"exit": "🟥", "crash": "🚨", "trim": "🟧", "rebuy": "🟩", "left": "🟦", "right": "🟩", "bull": "✅",
             "lstop": "⛔"}


def _n(x, nd=0):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    return f"{x:,.{nd}f}"


def _p(x, nd=1, sign=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x * 100:+.{nd}f}%" if sign else f"{x * 100:.{nd}f}%"


def badge(label: str, message: str, color: str) -> str:
    def enc(t):
        return quote(t.replace("-", "--").replace("_", "__").replace(" ", "_"), safe="")
    return f"![{label}](https://img.shields.io/badge/{enc(label)}-{enc(message)}-{color}?style=for-the-badge)"


def _alert(kind: str, lines: list[str]) -> str:
    if all(ln.startswith("- ") for ln in lines):
        body = "\n".join(f"> {ln}" for ln in lines)
    else:  # 一般文字行：用 <br> 強制換行，避免 GitHub 把多行併成一段
        body = "\n".join(f"> {ln}" + ("<br>" if i < len(lines) - 1 else "") for i, ln in enumerate(lines))
    return f"> [!{kind}]\n{body}\n"


def _money(x, cur):
    if x is None or x != x:
        return "—"
    return f"NT$ {x:,.0f}" if cur == "TWD" else f"US$ {x:,.0f}"


# ---------------------------------------------------------------------------
# 圖表
# ---------------------------------------------------------------------------
def make_charts(snap: dict, summary: dict | None, markets: set | None = None, backtest: bool = True) -> dict:
    """markets＝要重畫走勢圖的市場（None＝全部）；backtest＝是否重畫回測圖。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = {}
    names = {"TW": "TAIEX", "US": "PHLX Semiconductor (SOX)"}
    for mk, m in snap["markets"].items():
        if markets is not None and mk not in markets:
            continue
        f = m["_f"].iloc[-260:]
        st = m["_state"]
        n0 = len(m["_f"]) - len(f)
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True,
                                      gridspec_kw={"height_ratios": [3.2, 1]}, dpi=90)
        ax.fill_between(f.index, f["bb_lo"], f["bb_up"], color="#90CAF9", alpha=0.18, label="Bollinger (20,2)")
        ax.plot(f.index, f["close"], color="#212121", lw=1.5, label="Close")
        for col, colr, lab in (("ma20", "#FB8C00", "MA20"), ("ma60", "#43A047", "MA60"),
                               ("ma120", "#8E24AA", "MA120"), ("ma200", "#E53935", "MA200")):
            ax.plot(f.index, f[col], color=colr, lw=1.0, label=lab)
        mode = st["mode"][n0:]
        for i in range(len(f)):
            if mode[i] == S.DEF:
                ax.axvspan(f.index[i] - pd.Timedelta(hours=12), f.index[i] + pd.Timedelta(hours=12),
                           color="#FFCDD2", alpha=0.35, lw=0)
        mk_style = {"crash_exit": ("v", "#B71C1C", 110), "bear_exit": ("v", "#E53935", 90), "trim": ("v", "#FB8C00", 60),
                    "rebuy": ("^", "#66BB6A", 60), "bull_reentry": ("^", "#1B5E20", 110), "left": ("^", "#1E88E5", 80),
                    "right1": ("^", "#2E7D32", 80), "right2": ("^", "#2E7D32", 80), "right_stop": ("x", "#6D4C41", 70),
                    "left_stop": ("x", "#4E342E", 80)}
        for e in st["events"]:
            if e["i"] < n0:
                continue
            mkr, col, sz = mk_style[e["kind"]]
            d = m["_f"].index[e["i"]]
            y = m["_f"]["close"].iloc[e["i"]]
            ax.scatter([d], [y * (0.975 if mkr == "^" else 1.025)], marker=mkr, color=col, s=sz, zorder=5)
        for lv in m["levels"]:
            if lv["price"]:
                ax.axhline(lv["price"], color={"exit": "#C62828", "crash": "#B71C1C", "trim": "#EF6C00", "rebuy": "#2E7D32",
                                               "left": "#1565C0", "right": "#2E7D32", "bull": "#1B5E20",
                                               "lstop": "#4E342E"}[lv["kind"]],
                           ls="--", lw=0.8, alpha=0.7)
        ax.set_title(f"{names.get(mk, mk)}  {m['date']}  close {m['close']:,.0f}  ({m['chg_pct']:+.2%})   "
                     f"red zone = defensive mode", fontsize=11)
        ax.legend(loc="upper left", fontsize=7, ncol=6)
        ax.grid(alpha=0.25)
        ax2.step(f.index, st["target"][n0:] * 100, where="post", color="#3949AB", lw=1.4)
        ax2.set_ylim(-5, 105)
        ax2.set_ylabel("Model target %", fontsize=8)
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        p = IMG_DIR / f"chart_{mk}.png"
        fig.savefig(p)
        plt.close(fig)
        files[mk] = p
    if summary and backtest:
        from .config import RESULTS_DIR

        for mk in summary.get("markets", {}):
            fp = RESULTS_DIR / f"{mk}_equity.csv"
            if not fp.exists():
                continue
            eq = pd.read_csv(fp, index_col=0, parse_dates=True)
            if len(eq) < 30:
                continue
            fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True,
                                          gridspec_kw={"height_ratios": [3, 1]}, dpi=90)
            s_ = eq["strategy"] / eq["strategy"].iloc[0]
            b_ = eq["buy_hold"] / eq["buy_hold"].iloc[0]
            ax.plot(eq.index, s_, color="#1E88E5", lw=1.6, label="Strategy (model)")
            ax.plot(eq.index, b_, color="#9E9E9E", lw=1.2, label="Buy & hold leveraged ETF (proxy)")
            ax.set_yscale("log")
            ax.legend(loc="upper left", fontsize=8)
            ax.grid(alpha=0.25, which="both")
            ax.set_title(f"{names.get(mk, mk)} -> {'00685L (2x)' if mk == 'TW' else 'SOXL (3x)'}  backtest (log scale)",
                         fontsize=11)
            ax2.fill_between(eq.index, (s_ / s_.cummax() - 1) * 100, 0, color="#1E88E5", alpha=0.35, label="Strategy DD")
            ax2.plot(eq.index, (b_ / b_.cummax() - 1) * 100, color="#9E9E9E", lw=0.8, label="Buy&hold DD")
            ax2.set_ylabel("Drawdown %", fontsize=8)
            ax2.legend(loc="lower left", fontsize=7)
            ax2.grid(alpha=0.25)
            fig.tight_layout()
            p = IMG_DIR / f"backtest_{mk}.png"
            fig.savefig(p)
            plt.close(fig)
            files[f"bt_{mk}"] = p
    return files


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------
def _action_cell(s: dict, settings: dict) -> str:
    h = settings["holdings"][s["code"]]
    if s["action"] == "SELL":
        amt = _money(s["amount"], s["currency"])
        return f"🔻 **賣出 {s['qty_text']}**（約 {amt}）"
    if s["action"] == "BUY":
        amt = _money(s["amount"], s["currency"])
        return f"🔺 **買進 {s['qty_text']}**（約 {amt}）"
    if h.get("sell_only"):
        return "⏸️ 續抱（只賣不買）"
    return "⏸️ 續抱／不動作"


def build_readme(settings: dict, snap: dict, summary: dict | None, charts: dict) -> str:
    now = datetime.now(TZ_TW).strftime("%Y-%m-%d %H:%M")
    app = settings.get("app", {})
    mks = snap["markets"]
    L = []
    L.append("<!-- 本檔由系統自動產生（python -m monitor update），請勿手動編輯；設定請改 config/settings.yaml -->")
    L.append('<div align="center">\n')
    L.append(f"# 📊 {app.get('title', '台股美股監測系統')}\n")
    dates = "　｜　".join(f"{m['flag']} {m['index_name']}資料至 **{m['date']}**" for m in mks.values())
    L.append(f"**更新：{now}（台北）**　｜　{dates}\n")
    bl = []
    for mk, m in mks.items():
        bl.append(badge(f"{m['name']} {m['index_name']}", f"{m['status']['emoji']} {m['status']['title']}",
                        COLOR_HEX.get(m["status"]["color"], "555555")))
    L.append("  ".join(bl) + "\n")
    L.append("</div>\n")

    # ---------------- 今日操作重點 ----------------
    L.append("## 🚦 今日操作重點\n")
    L.append("| 標的（依據） | 市場狀態 | 模型目標部位 | 你的實際部位 | 👉 建議動作 |")
    L.append("|---|---|:---:|:---:|---|")
    for s in snap["suggestions"]:
        h = settings["holdings"][s["code"]]
        m = mks.get(s["market"])
        basis = f"{m['index_name']}" if m else "—"
        stt = f"{m['status']['emoji']} {m['status']['title']}" if m else "—"
        if s.get("sell_only"):
            tgt = "只賣不買"
            act_txt = f"{SIG['bear'] if s['defensive'] else SIG['bull']} {'費半空頭防守' if s['defensive'] else '費半多頭'}"
            pos = snap["book"].positions.get(s["code"])
            L.append(f"| {m['flag'] if m else ''} **{s['code']}** {h['name']} | {act_txt} | {tgt} | {pos.shares:,.0f} 股 | "
                     f"{'🔻 **可賣出 ' + s['qty_text'] + '**（約 ' + _money(s['amount'], s['currency']) + '）' if s['action'] == 'SELL' else '⏸️ 續抱（只賣不買）'} |")
            continue
        L.append(f"| {m['flag'] if m else ''} **{s['code']}** {h['name']}（看{basis}） | {stt} | **{s['target_pct']:.0%}** "
                 f"| {s['actual_pct']:.0%} | {_action_cell(s, settings)} |")
    hg = snap.get("hedge")
    if hg and not hg.get("error"):
        m = mks.get((settings.get("futures") or {}).get("market", "TW"))
        L.append(f"| {m['flag'] if m else ''} **{hg['short_name']}空單（{hg['instrument']}）** 避險 00685L（看{m['index_name'] if m else '加權指數'}） "
                 f"| {hg['status']['emoji']} {hg['status']['title']} | 空單 **{hg['target']} 口** | {hg['current']} 口 | {_hedge_cell(hg)} |")
    L.append("")
    L.append("<sub>部位% = 資金池（持股市值＋該池現金）已投入的比例。台股池 = 00685L＋台股現金；美股池 = SOXL＋MUU＋美股現金"
             "（兩檔依 settings.yaml 的 sleeve_weight 分配）。差距小於 4% 不建議交易。</sub>\n")

    for mk, m in mks.items():
        lines = [f"**{m['flag']} {m['name']}｜{m['index_name']} {_n(m['close'])}（{_p(m['chg_pct'], 2)}）→ "
                 f"{m['status']['emoji']} {m['status']['title']}，模型目標部位 {m['target']:.0%}**"]
        if m["today_events"]:
            lines.append("今日訊號：" + "、".join(e["label"] for e in m["today_events"]))
        else:
            lines.append("今日無新訊號，維持目標部位。")
        if m["mode"] == "DEF" and m.get("last_defense_event"):
            e = m["last_defense_event"]
            lines.append(f"空頭防守自 {e['date']}（{e['label']}，指數 {_n(e['index_close'])}）起；"
                         f"左側已買 {m['left_n']}/3 批、右側 {m['right_n']}/2 批。")
        elif m["mode"] == "BULL" and m.get("last_bull_event"):
            e = m["last_bull_event"]
            lines.append(f"多頭自 {e['date']} 確認（指數 {_n(e['index_close'])}）；已高檔調節 {m['trimmed']:.0%}。")
        hg = snap.get("hedge")
        if hg and not hg.get("error") and mk == (settings.get("futures") or {}).get("market", "TW"):
            lines.append(_hedge_line(hg))
        nxt = [lv for lv in m["levels"] if lv["kind"] in ("left", "right", "bull", "exit", "crash", "trim", "lstop")]
        if nxt:
            lines.append("下一步：" + "；".join(
                f"{KIND_ICON.get(lv['kind'], '•')} {lv['label'].split('：')[0]} → {lv['action']}"
                + (f"（{_n(lv['price'])}，{_p(lv['dist'])}）" if lv["price"] else "") for lv in nxt[:3]))
        L.append(_alert(m["status"]["alert"], lines))
    # 警示
    warns = []
    for mk, m in mks.items():
        for w in m["warnings"]:
            warns.append((ALERT_ORDER.get(w["level"], 9), w["level"], f"{m['flag']} {w['text']}"))
    nxt_vest = snap["vests"].head(1)
    if len(nxt_vest):
        v = nxt_vest.iloc[0]
        days = (v["vest_date"] - pd.Timestamp(datetime.now(TZ_TW).date())).days
        if days <= 30:
            warns.append((3, "NOTE", f"🇺🇸 MU RSU 將於 {v['vest_date']:%Y-%m-%d}（{days} 天後）歸屬 {int(v['shares'])} 股，系統會自動加入持股。"))
    if warns:
        L.append("### ⚠️ 注意事項\n")
        warns.sort()
        for lvl in ("CAUTION", "WARNING", "IMPORTANT", "NOTE"):
            items = [t for _, l, t in warns if l == lvl]
            if items:
                L.append(_alert(lvl, ["- " + t for t in items]))

    # ---------------- 期貨空單避險 ----------------
    L.extend(_hedge_section(settings, snap, summary))

    # ---------------- 關鍵價位 ----------------
    L.append("## 🎯 關鍵價位（收盤確認才算數）\n")
    for mk, m in mks.items():
        L.append(f"### {m['flag']} {m['index_name']}　{_n(m['close'])}　{_p(m['chg_pct'], 2)}　"
                 f"（5日 {_p(m['ret5'])}｜20日 {_p(m['ret20'])}）\n")
        L.append("| | 價位 | 距現價 | 觸發條件 | 動作 |")
        L.append("|:---:|---:|---:|---|---|")
        rows = [lv for lv in m["levels"] if lv["price"]]
        placed = False
        for lv in rows:
            if not placed and lv["price"] < m["close"]:
                L.append(f"| ➡️ | **{_n(m['close'])}** | 現價 | — | — |")
                placed = True
            L.append(f"| {KIND_ICON.get(lv['kind'], '•')} | {_n(lv['price'])} | {_p(lv['dist'])} | {lv['label']} | {lv['action']} |")
        if not placed:
            L.append(f"| ➡️ | **{_n(m['close'])}** | 現價 | — | — |")
        for lv in m["levels"]:
            if not lv["price"]:
                L.append(f"| {KIND_ICON.get(lv['kind'], '•')} | — | — | {lv['label']} | {lv['action']} |")
        L.append("")

    # ---------------- 指標燈號 ----------------
    L.append("## 🔎 技術指標＋籌碼燈號\n")
    L.append("🟢 偏多　🔴 偏空　🟠 過熱（調節區）　🔵 超賣（左側區）　⚪ 中性\n")
    for mk, m in mks.items():
        L.append(f"### {m['flag']} {m['index_name']}　🟢 {m['bull_count']} ／ 🔴 {m['bear_count']}\n")
        L.append("| 燈號 | 指標 | 數值 | 解讀 |")
        L.append("|:---:|---|---|---|")
        for c in m["checklist"]:
            L.append(f"| {SIG[c['signal']]} | {c['name']} | {c['value']} | {c['note']} |")
        L.append("")
        g = m["granville"]
        L.append("<details><summary>📐 葛蘭碧八大法則（今日／近5日觸發）</summary>\n")
        L.append("| 均線 | 法則 | 今日 | 近5日 |")
        L.append("|---|---|:---:|:---:|")
        for x in g:
            L.append(f"| {x['ma']} | {'🟢' if x['side'] == 'buy' else '🔴'} {x['name']} | {'✅' if x['today'] else '—'} | {x['recent'] or '—'} |")
        L.append("\n</details>\n")

    # ---------------- 持股 ----------------
    L.append("## 💼 持股與損益\n")
    L.append("| 標的 | 數量 | 均價 | 現價 | 市值 | 未實現損益 | 報酬率 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    val = snap["valuation"]
    for _, r in val.iterrows():
        h = settings["holdings"].get(r["code"], {})
        if r["shares"] <= 0 and r["realized"] == 0:
            continue
        lot = h.get("lot", 1)
        qty = f"{r['shares'] / lot:,.0f} 張" if lot > 1 else f"{r['shares']:,.0f} 股"
        pct = r["upl_pct"]
        icon = "🟢" if (r["upl"] or 0) > 0 else "🔴" if (r["upl"] or 0) < 0 else "⚪"
        pct_txt = _p(pct) if pct is not None and pct == pct else "（成本0）"
        dec = 2
        L.append(f"| **{r['code']}** {r['name']} | {qty} | {_n(r['avg_cost'], dec)} | {_n(r['price'], dec)} | "
                 f"{_money(r['value'], r['currency'])} | {icon} {_money(r['upl'], r['currency'])} | {pct_txt} |")
    for acct, v in snap["book"].cash.items():
        meta = settings["cash_accounts"].get(acct, {})
        if abs(v) > 0.5:
            L.append(f"| 💵 {meta.get('name', acct)} | | | | {_money(v, meta.get('currency'))} | | |")
    L.append("")
    L.append(f"**總資產約 NT$ {snap['total_twd']:,.0f}**（美元匯率 {snap['fx']:.2f}）\n")

    # ---------------- RSU ----------------
    v = snap["vests"]
    if len(v):
        L.append("## 📅 MU RSU 歸屬時程（到期自動加入持股）\n")
        L.append("| 歸屬日 | 股數 | 距今 |")
        L.append("|---|---:|---:|")
        today = pd.Timestamp(datetime.now(TZ_TW).date())
        for _, r in v.iterrows():
            L.append(f"| {r['vest_date']:%Y-%m-%d} | {int(r['shares'])} | {(r['vest_date'] - today).days} 天 |")
        L.append("\n<sub>完整時程：`config/settings.yaml` 的 `rsu.schedule`。MU 規則：只賣不買；費半轉空頭防守時建議賣出。</sub>\n")

    # ---------------- 回測 ----------------
    L.append("## 🧪 回測結果（3 / 5 / 10 / 15 / 20 / 25 / 30 年）\n")
    if not summary or not summary.get("markets"):
        L.append("> [!NOTE]\n> 回測尚未執行。GitHub Actions 第一次執行時會自動下載 30 年資料並完成回測與組合最佳化。\n")
    else:
        L.append(f"<sub>回測時間：{summary.get('generated_at', '—')}｜槓桿 ETF 以「指數日報酬 × 槓桿 − 費用 − 融資成本」模擬；"
                 "收盤訊號、隔日收盤成交；訊號勝率 = 買進後 20 日上漲／賣出後 20 日下跌的比例；交易勝率 = 每次賣出相對平均成本為正的比例。</sub>\n")
        for mk in settings["markets"]:
            sm = summary["markets"].get(mk)
            mm = settings["markets"][mk]
            if not sm:
                L.append(f"### {mm['flag']} {mm['index_name']} → {mm['proxy']['symbol']}\n")
                L.append(_pending_note(mk, mm, summary))
                continue
            L.append(f"### {mm['flag']} {mm['index_name']} → {mm['proxy']['symbol']}（{mm['proxy']['leverage']} 倍）"
                     f"　資料 {sm['data_start']} ~ {sm['data_end']}（{sm['span_years']} 年）\n")
            if sm.get("manual"):
                L.append(f"<sub>📥 其中 {sm['manual'][0]} ~ {sm['manual'][1]}（{sm['manual'][2]:,} 筆）使用 data/import 的自備 CSV，"
                         "其餘日期由 Yahoo／FinMind／證交所補上。</sub>\n")
            L.append("| 期間 | 策略年化 | 買進持有年化 | 策略最大回撤 | 持有最大回撤 | 訊號勝率 | 交易勝率 | 訊號數 | 平均持股 |")
            L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for w in sm["windows"]:
                if not w.get("available"):
                    L.append(f"| {w['years']} 年 | ⏳ 資料不足 | | | | | | | |")
                    continue
                better = "🟢" if w["cagr"] > w["bh_cagr"] else "🔴"
                L.append(f"| {w['years']} 年<sub>（{w['start'][:7]}起）</sub> | {better} **{_p(w['cagr'])}** | {_p(w['bh_cagr'])} | "
                         f"{_p(w['mdd'], 0)} | {_p(w['bh_mdd'], 0)} | {_p(w['win_rate'], 0, False)}"
                         f"<sub>（{w['wins']}/{w['judged']}）</sub> | {_p(w['trade_win_rate'], 0, False)} | {w['signals']} | {_p(w['exposure'], 0, False)} |")
            if sm.get("muu_windows"):
                L.append("\n<details><summary>MUU（美光 2 倍）以同一套費半訊號操作的回測</summary>\n")
                L.append("| 期間 | 策略年化 | 持有年化 | 策略回撤 | 持有回撤 | 訊號勝率 |")
                L.append("|---|---:|---:|---:|---:|---:|")
                for w in sm["muu_windows"]:
                    if w.get("available"):
                        L.append(f"| {w['years']} 年 | {_p(w['cagr'])} | {_p(w['bh_cagr'])} | {_p(w['mdd'], 0)} | {_p(w['bh_mdd'], 0)} | {_p(w['win_rate'], 0, False)} |")
                L.append("\n</details>\n")
            L.append("")
            L.append(f"**🏆 最佳組合**（{'分段最佳化 ' + str(sm.get('evaluated', 0)) + ' 組' if sm.get('evaluated') else '使用中組合'}）：\n")
            L.append("| 模組 | 設定 |")
            L.append("|---|---|")
            for k_, v_ in S.describe_combo(sm["combo"], mm["thresholds"], int(settings.get("action", {}).get("left_steps", 3)),
                                           S.ActionCfg.from_settings(settings)):
                L.append(f"| {k_} | {v_} |")
            L.append("")
            if sm.get("chips_included") is False:
                L.append("> [!IMPORTANT]\n> 這次最佳化只比較了技術面＋VIX 組合：籌碼資料只有 "
                         f"{_chip_span(sm)}（需 ≥ 3 年），外資／期貨／融資濾網尚未納入。"
                         "GitHub Actions 下載籌碼後會自動再最佳化一次並鎖定。\n")
            elif sm.get("chips_from"):
                L.append(f"<sub>籌碼資料自 {sm['chips_from']} 起（更早期間籌碼濾網視為中性）。</sub>\n")
            if sm.get("stale"):
                err = (summary.get("errors") or {}).get(mk)
                L.append("> [!WARNING]\n> 這次回測沒有完成" + (f"（{err}）" if err else "（資料暫時不足）")
                         + "，以上沿用上一次的回測結果；下次排程會自動重跑。\n")
            if not sm.get("full_history"):
                L.append("> [!NOTE]\n> 本次回測資料不足 30 年，部分長期間顯示「資料不足」；GitHub Actions 取得完整歷史後會自動重新最佳化並鎖定。\n")
            if f"bt_{mk}" in charts:
                L.append(f"![{mk} backtest](docs/img/backtest_{mk}.png)\n")

    # ---------------- 參數掃描 ----------------
    if summary and summary.get("markets"):
        L.extend(_sweep_section(settings, summary, charts))

    # ---------------- 近期訊號 ----------------
    L.append("## 📜 近期模型訊號\n")
    L.append("| 日期 | 市場 | 訊號 | 指數 | 部位變化 |")
    L.append("|---|---|---|---:|---|")
    evs = []
    for mk, m in mks.items():
        for e in m["events"]:
            evs.append((e["date"], m["flag"], e))
    for d, fl, e in sorted(evs, key=lambda x: x[0], reverse=True)[:14]:
        L.append(f"| {d} | {fl} | {e['label']} | {_n(e['index_close'])} | {e['before']:.0%} → **{e['after']:.0%}** |")
    L.append("")

    # ---------------- 圖 ----------------
    L.append("## 📈 走勢圖（紅底＝空頭防守期間；▲買進 ▼賣出；虛線＝關鍵價位）\n")
    for mk in mks:
        if mk in charts:
            L.append(f"![{mk}](docs/img/chart_{mk}.png)\n")

    # ---------------- 使用方式 ----------------
    L.append("## ✍️ 如何更新持股（下單後記一筆）\n")
    L.append("1. 打開 [`data/transactions.yaml`](data/transactions.yaml) → 右上角 ✏️（Edit this file）。")
    L.append("2. 在最下面加一行：`  - 日期, 代號, 動作, 數量, 價格, 手續費, 備註` → **Commit changes**。")
    L.append("3. 約 1～3 分鐘後 README 自動重算（Actions 分頁可看進度）。\n")
    L.append("```yaml\n"
             "  - 2027-01-05, 00685L, SELL, 207張, 7.70, 1600, 範例：依建議減碼\n"
             "  - 2027-01-05, SOXL, SELL, 354, 45.10, 0, 範例\n"
             "  - 2027-02-10, 00685L, BUY, 50張, 7.20, 500, 範例：右側第1批\n"
             "  - 2027-03-02, TMF, SHORT, 11口, 31200, 250, 202703（範例：微台空單，備註填合約月份）\n"
             "  - 2027-04-15, TMF, COVER, 11口, 33500, 250, 202704（範例：回補）\n"
             "  - 2027-05-02, CASH_TW, DEPOSIT, 100000, 1, 0, 範例：加碼資金\n```\n")
    L.append("| 動作 | 用途 | 數量欄 |")
    L.append("|---|---|---|")
    L.append("| `BUY`／`SELL` | 買進／賣出 | 台股寫 `50張` 或股數 `50000`；美股寫股數 |")
    L.append("| `SHORT`／`COVER` | 期貨空單建倉／回補（代號 `TMF` 微台、`MTX` 小台） | 口數，例如 `11口`；價格＝成交點數 |")
    L.append("| `DEPOSIT`／`WITHDRAW` | 現金存入／提出（代號 `CASH_TW`、`CASH_US`，價格填 1） | 金額 |")
    L.append("| `VEST`／`DIV`／`SPLIT` | RSU／ESPP 入帳、現金股利、分割合併 | 股數／金額／比例 |")
    L.append("\n<sub>賣出 00685L 的錢與期貨損益自動計入台股資金池 `CASH_TW`；賣出 SOXL／MUU 的錢進 `CASH_US`。"
             "MU 的 RSU 依 `config/settings.yaml` 的 `rsu.schedule` 到期自動入帳。轉倉＝回補舊月份＋做空新月份兩筆。</sub>\n")
    L.append("📘 部署與設定：[docs/SETUP.md](docs/SETUP.md)　｜　🧭 策略邏輯與回測假設：[docs/STRATEGY.md](docs/STRATEGY.md)\n")
    L.append("<details><summary>⚙️ 資料來源狀態</summary>\n")
    if snap.get("status"):
        for lvl, msg in snap["status"]:
            L.append(f"- {'⚠️' if lvl != 'info' else 'ℹ️'} {msg}")
    else:
        L.append("- ✅ 所有資料來源正常")
    L.append("\n價格：Yahoo Finance（備援 FRED／證交所）｜籌碼：FinMind、證交所、期交所｜總經：FRED\n")
    L.append("</details>\n")
    L.append("---\n<sub>⚠️ 本系統為個人研究工具，依使用者設定的規則與歷史回測產生訊號，不保證未來績效，亦非投資建議。"
             "槓桿 ETF 波動與耗損極大，請自行評估風險。</sub>\n")
    return "\n".join(L)


def write_readme(text: str) -> None:
    (ROOT / "README.md").write_text(text, encoding="utf-8")


def _sweep_section(settings: dict, summary: dict, charts: dict) -> list[str]:
    L = ["## 🎛️ 最佳調節比例 × 左側分批間距 × 左右側比例（回測參數掃描）\n"]
    L.append("<sub>方法：以使用中的組合為基礎，掃描「每次調節比例 × 最多次數」與「左側規則 × 第一批門檻 × 分批間距」；"
             "分數＝報酬45%＋勝率35%＋風險20%（各視窗平均後排名）；選擇時與相鄰參數平均（避免挑到單一尖峰），"
             "並以前後半段資料做樣本內／樣本外驗證。左右側比例另以「分段最大落差最小」挑選（見③）。</sub>\n")
    for mk, mm in settings["markets"].items():
        sm = summary["markets"].get(mk)
        sw = (sm or {}).get("sweep")
        L.append(f"### {mm['flag']} {mm['index_name']} → {mm['proxy']['symbol']}\n")
        if not sw:
            L.append("> [!NOTE]\n> 尚未掃描（資料不足）。GitHub Actions 取得完整歷史後，最佳化第 5 段會自動完成並顯示在這裡。\n")
            continue
        fin = sw["final"]
        step, cnt = S.trim_step_of(fin), S.trim_count_of(fin)
        no_trim = fin.get("trim") == "none" or cnt == 0
        head = ("不做高檔調節（回測顯示調節會拉低報酬）" if no_trim else
                f"每次調節 {S.fmt_pct(step)}、最多 {cnt} 次（累計 {S.fmt_pct(fin.get('max_trim'))}）")
        shr = sw.get("share") or {}
        if shr.get("applied") and shr.get("pick") is not None:
            sh_head = f"｜左右側：左 {S.fmt_pct(shr['pick'])}／右 {S.fmt_pct(1 - shr['pick'])}"
        elif shr:
            sh_head = f"｜左右側：維持 {S.fmt_pct(shr.get('pref', 0.6))}／{S.fmt_pct(1 - shr.get('pref', 0.6))}（資料未滿 30 年）"
        else:
            sh_head = ""
        L.append(f"**🏆 最佳：{head}｜左側：{sw.get('thresholds_desc', '')}{sh_head}**\n")
        cmp = sw.get("compare")
        if cmp:
            pc = cmp["pref_combo"]
            pls = S.left_share_of(pc, S.ActionCfg.from_settings(settings))
            L.append(f"| 期間 | 原設定（調節 {S.fmt_pct(S.trim_step_of(pc))}×{S.trim_count_of(pc)}、左右 {pls * 100:.0f}／{(1 - pls) * 100:.0f}）年化 | 最佳 年化 | 原設定 最大回撤 | 最佳 最大回撤 | 原設定 訊號勝率 | 最佳 訊號勝率 |")
            L.append("|---|---:|---:|---:|---:|---:|---:|")
            for a, b in zip(cmp["pref_windows"], cmp["final_windows"]):
                if not (a.get("available") and b.get("available")):
                    continue
                L.append(f"| {a['years']} 年 | {_p(a['cagr'])} | **{_p(b['cagr'])}** | {_p(a['mdd'], 0)} | **{_p(b['mdd'], 0)}** | "
                         f"{_p(a['win_rate'], 0, False)} | **{_p(b['win_rate'], 0, False)}** |")
            L.append("")
        rows = sw.get("trim_by_step") or []
        if rows:
            ys = sorted({int(k.split("_")[1][:-1]) for r in rows for k in r if k.startswith("cagr_")})
            lo, hi = (ys[0], ys[-1]) if ys else (None, None)
            shown = sw.get("trim_rule_shown") or sw["trim_rule"]
            L.append(f"**① 調節比例**（觸發條件：{S.TRIMS.get(shown, shown)}）"
                     + ("：最佳是「不調節」，下表列出次佳觸發條件在各比例下的結果做對照" if no_trim else "") + "\n")
            L.append(f"| 每次調節 | 最佳次數 | {hi}年年化 | {hi}年最大回撤 | {lo}年年化 | 訊號勝率 | 綜合分數 |")
            L.append("|---:|:---:|---:|---:|---:|---:|---:|")
            nr = sw.get("trim_none")
            if nr:
                L.append(f"| {'🏆 ' if no_trim else ''}不調節 | — | {_p(nr.get(f'cagr_{hi}y'))} | {_p(nr.get(f'mdd_{hi}y'), 0)} | {_p(nr.get(f'cagr_{lo}y'))} | "
                         f"{_p(nr.get('win'), 0, False)} | {nr.get('smooth', nr.get('score', 0)):.2f} |")
            for r in rows:
                if r.get("count", 1) == 0 and nr:
                    continue  # 「不調節」已在上一列
                star = "🏆 " if (not no_trim and abs(r["step"] - step) < 1e-9) else ""
                L.append(f"| {star}{S.fmt_pct(r['step'])} | {r['count']} | {_p(r.get(f'cagr_{hi}y'))} | {_p(r.get(f'mdd_{hi}y'), 0)} | "
                         f"{_p(r.get(f'cagr_{lo}y'))} | {_p(r.get('win'), 0, False)} | {r.get('smooth', r.get('score', 0)):.2f} |")
            th_ = rows[-1].get("trim_hit")
            if th_ is not None:
                L.append(f"\n<sub>調節訊號共 {rows[-1].get('n_trims', 0)} 次；調節後 20 日真的下跌的比例 {_p(th_, 0, False)}"
                         "（多數時候還會再漲一段，真正的價值在少數大頭部）。</sub>\n")
        rows = sw.get("left_by_gap") or []
        if rows:
            ys = sorted({int(k.split("_")[1][:-1]) for r in rows for k in r if k.startswith("cagr_")})
            lo, hi = (ys[0], ys[-1]) if ys else (None, None)
            L.append(f"**② 左側分批間距**（規則：{S.LEFT_SHORT.get(sw['left_rule'], sw['left_rule'])}"
                     f"{'；VIX≥35 後回落15% 才買' if sw['left_rule'] == 'vix_fear' else ''}）\n")
            L.append(f"| 間距 | 第一批門檻 | {hi}年年化 | {hi}年最大回撤 | {lo}年年化 | 左側買點20日勝率 | 左側買進次數 | 綜合分數 |")
            L.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
            g0 = float(fin.get("left_gap") or 0)
            for r in rows:
                star = "🏆 " if abs(r["gap"] - g0) < 1e-9 and abs((r.get("first") or 0) - float(fin.get("left_first") or 0)) < 1e-9 else ""
                L.append(f"| {star}{S.fmt_pct(r['gap'])} | {S.fmt_pct(r['first']) if r.get('first') else '—'} | {_p(r.get(f'cagr_{hi}y'))} | "
                         f"{_p(r.get(f'mdd_{hi}y'), 0)} | {_p(r.get(f'cagr_{lo}y'))} | {_p(r.get('left_hit'), 0, False)} | "
                         f"{r.get('n_left', 0)} | {r.get('smooth', r.get('score', 0)):.2f} |")
            L.append("")
        bpr = sw.get("left_best_per_rule") or []
        if bpr:
            L.append("<details><summary>各種左側規則的最佳參數比較</summary>\n")
            L.append("| 左側規則 | 最佳第一批門檻 | 最佳間距 | 綜合分數 |")
            L.append("|---|---:|---:|---:|")
            for r in bpr:
                L.append(f"| {S.LEFT_SHORT.get(r['rule'], r['rule'])} | {S.fmt_pct(r['first']) if r.get('first') else '—'} | "
                         f"{S.fmt_pct(r['gap'])} | {r.get('score', 0):.2f} |")
            L.append("\n</details>\n")
        L.extend(_share_block(shr))
        v = sw.get("validation") or {}
        if v.get("in_sample"):
            a, b = v["in_sample"], v["out_sample"]
            pi, po = (cmp or {}).get("pref_in"), (cmp or {}).get("pref_out")
            L.append(f"**④ 樣本內／樣本外驗證**（以 {v['split_date']} 切成前後兩段）\n")
            L.append("| 區段 | 原設定 年化 | 最佳 年化 | 原設定 回撤 | 最佳 回撤 | 買進持有 年化 |")
            L.append("|---|---:|---:|---:|---:|---:|")
            if pi and po:
                L.append(f"| 前半段 | {_p(pi['cagr'])} | **{_p(a['cagr'])}** | {_p(pi['mdd'], 0)} | **{_p(a['mdd'], 0)}** | {_p(a['bh_cagr'])} |")
                L.append(f"| 後半段 | {_p(po['cagr'])} | **{_p(b['cagr'])}** | {_p(po['mdd'], 0)} | **{_p(b['mdd'], 0)}** | {_p(b['bh_cagr'])} |")
            tc, lc = v.get("trim_is_oos_corr"), v.get("left_is_oos_corr")
            L.append(f"\n<sub>調節參數的前後段排名相關 {tc:+.2f}（越接近 +1 越穩定）；左側參數 {lc:+.2f}"
                     "（左側只在大跌時觸發、樣本少，排名較不穩定，結論信心較低）。</sub>\n")
        if f"sweep_{mk}" in charts or (IMG_DIR / f"sweep_{mk}.png").exists():
            L.append(f"![{mk} sweep](docs/img/sweep_{mk}.png)\n")
    return L


def _hedge_cell(hg: dict) -> str:
    nm = hg["short_name"]
    if hg["action"] == "SHORT":
        return (f"🔻 **做空{nm} {hg['delta']} 口**（{hg['near']['code']} 月；保證金約 NT$ {hg['delta'] * hg['margin']:,.0f}，"
                f"建議期貨帳戶備妥 NT$ {hg['delta'] * hg['per_contract_cash']:,.0f}）")
    if hg["action"] == "COVER":
        return f"🔺 **回補{nm} {-hg['delta']} 口**"
    if hg.get("roll"):
        return f"🔁 **{hg['roll']['text']}**"
    if hg["current"] > 0:
        return f"⏸️ 維持空單 {hg['current']} 口"
    lv = next((x for x in hg.get("levels", []) if x.get("trigger")), None)
    return ("⏸️ 不動作" + (f"（啟動價位 {_n(lv['trigger'])}，距今 {_p(lv['trigger_dist'])}）" if lv else ""))


def _hedge_line(hg: dict) -> str:
    lv = next((x for x in hg.get("levels", []) if x.get("trigger")), None)
    if hg["on"]:
        cov = next((x for x in hg.get("levels", []) if x.get("cover")), None)
        tail = f"；回補：{cov['cover_cond']}（{_p(cov['cover_dist'])}）" if cov else ""
        return f"🛡️ {hg['short_name']}避險：{hg['status']['emoji']} {hg['status']['title']}（{hg['on_since']} 起啟動）{tail}"
    tail = f"；啟動：{lv['cond']}（距今 {_p(lv['trigger_dist'])}）" if lv else ""
    return f"🛡️ {hg['short_name']}避險：{hg['status']['emoji']} {hg['status']['title']}{tail}"


def _hedge_section(settings: dict, snap: dict, summary: dict | None) -> list[str]:
    hg = snap.get("hedge")
    if not hg:
        return []
    L = [f"## 🛡️ {hg.get('short_name', '微台')}空單避險（只做空、只用來保護 00685L）\n"]
    if hg.get("error"):
        L.append(_alert("WARNING", [f"今日避險建議計算失敗：{hg['error']}（現貨建議不受影響）"]))
        return L
    nm, inst = hg["short_name"], hg["instrument"]
    lines = [f"**{hg['status']['emoji']} {hg['status']['title']}**　｜　規則：{hg['rule_short']}　｜　建議空單 {hg['target']} 口、目前 {hg['current']} 口"]
    if hg.get("roll"):
        lines.append("🔁 " + hg["roll"]["text"])
    if hg["action"] == "SHORT":
        lines.append(f"👉 收盤確認後，可在今天盤後（15:00 起）或明天日盤做空 {hg['near']['label']} {nm} {hg['delta']} 口，"
                     f"成交後在 `data/transactions.yaml` 記一筆 SHORT。")
    elif hg["action"] == "COVER":
        lines.append(f"👉 回補 {nm} {-hg['delta']} 口，成交後在 `data/transactions.yaml` 記一筆 COVER。")
    L.append(_alert(hg["status"]["alert"], lines))
    L.append("| 項目 | 內容 |")
    L.append("|---|---|")
    L.append(f"| 🧭 規則（30 年回測選出） | {hg['rule_text']}；空單口數＝00685L 市值 × 2（兩倍槓桿）÷（指數 × {hg['mult']:.0f} 元）× {hg['ratio']:.0%} |")
    for lv in hg.get("levels", []):
        if lv.get("trigger"):
            L.append(f"| 🔴 啟動（建立空單） | {lv['cond']}　→ 距今 **{_p(lv['trigger_dist'])}** |")
        else:
            L.append(f"| 🔴 啟動（建立空單） | {lv['cond']} |")
        if lv.get("cover"):
            L.append(f"| 🟢 回補（空單出場） | {lv['cover_cond']}（距今 {_p(lv['cover_dist'])}）；轉多頭時一併回補 |")
    L.append(f"| 📏 目前若全額避險 | 約 {hg['full_hedge']:.1f} 口{nm}（00685L 市值 NT$ {hg['spot_value']:,.0f} × 2 ÷ 每口契約價值 NT$ {hg['notional_per']:,.0f}）；"
             f"現金最多可支撐 {hg['capacity']} 口 |")
    est = hg.get("estimate")
    if est:
        L.append(f"| 🧮 啟動時預估 | 指數 {_n(est['price'])} 時約 **{est['contracts']} 口**，原始保證金約 NT$ {est['margin']:,.0f}；"
                 f"建議期貨帳戶備妥 NT$ {est['cash_need']:,.0f}（含 {hg['buffer']:.0%} 緩衝） |")
    L.append(f"| 💳 每口保證金 | 原始 NT$ {hg['margin']:,.0f}／維持 NT$ {hg['maint']:,.0f}（{hg.get('margin_date') or '—'}）；"
             f"每口另備契約價值 {hg['buffer']:.0%} 當緩衝 → 每口約需 NT$ {hg['per_contract_cash']:,.0f} |")
    L.append(f"| 📅 合約 | 近月 {hg['near']['label']}、次月 {hg['next']['label']}；最後交易日＝每月第 3 個星期三（遇假日順延），"
             "到期前 2 個交易日提醒轉倉 |")
    if hg.get("small_ratio"):
        L.append(f"| 🔄 換小台 | 5 口{nm}＝1 口小台（MTX）；熟練後把 `config/settings.yaml → futures.instrument` 改成 `MTX` 即可 |")
    L.append("")
    pos = [r for r in hg.get("positions", []) if r["contracts"] > 0 or r["realized"]]
    if pos:
        L.append("| 期貨部位 | 口數 | 建倉均價 | 估計現價（加權指數） | 未實現損益 | 已實現損益 | 合約 |")
        L.append("|---|---:|---:|---:|---:|---:|---|")
        for r in pos:
            u = r["unrealized"]
            L.append(f"| {r['name']}（{r['symbol']}） | {r['contracts']:,.0f} | {_n(r['avg_price'])} | {_n(r['mark'])} | "
                     f"{'🟢' if u >= 0 else '🔴'} NT$ {u:,.0f} | NT$ {r['realized']:,.0f} | {r['month'] or '—'} |")
        L.append("\n<sub>未實現損益以加權指數收盤估算；期貨實際價格有正／逆價差，請以期貨商帳戶為準。</sub>\n")
    # 回測
    sm = (summary or {}).get("markets", {}).get((settings.get("futures") or {}).get("market", "TW"), {})
    hs = sm.get("hedge")
    if hs and hs.get("windows"):
        L.append(f"**📊 回測：{sm.get('combo', {}).get('left_share') and '左側 ' + S.fmt_pct(sm['combo']['left_share']) + '／右側 ' + S.fmt_pct(1 - sm['combo']['left_share']) or ''} 現貨策略 ＋ {nm}空單（{hs['rule_short']}）**\n")
        L.append("| 期間 | 不避險 年化 | 含避險 年化 | 不避險 最大回撤 | 含避險 最大回撤 | 空單次數 | 空單勝率 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for a, b in zip(sm.get("windows", []), hs["windows"]):
            if not (a.get("available") and b.get("available")):
                continue
            better = "🟢 " if b["mdd"] > a["mdd"] + 0.005 else ""
            L.append(f"| {a['years']} 年 | {_p(a['cagr'])} | **{_p(b['cagr'])}** | {_p(a['mdd'], 0)} | {better}**{_p(b['mdd'], 0)}** | "
                     f"{b.get('h_n', 0)} | {_p(b.get('h_win'), 0, False) if b.get('h_n') else '—'} |")
        st_ = hs.get("stats") or {}
        if st_.get("n"):
            L.append(f"\n<sub>全期共 {st_['n']} 次空單、勝率 {_p(st_['win_rate'], 0, False)}、平均每次 {_p(st_['avg_pnl'])}（占總資產）、"
                     f"最好 {_p(st_['best'])}、最差 {_p(st_['worst'])}、平均持有 {st_['avg_days']:.0f} 個交易日；持有空單的時間占 {_p(hs['time_hedged'], 1, False)}。"
                     "空單像保險：多數時候不用、勝率不高，但在 2000–01、2008 這種長空頭能大幅降低虧損。</sub>\n")
        tl = [t for t in hs.get("trades", []) if t.get("pnl") is not None][-8:]
        if tl:
            L.append("<details><summary>最近幾次空單（回測）</summary>\n")
            L.append("| 建立 | 回補 | 建立時指數 | 回補時指數 | 損益（占總資產） |")
            L.append("|---|---|---:|---:|---:|")
            for t in tl:
                L.append(f"| {t['open']} | {t['close'] or '持有中'} | {_n(t['idx_open'])} | {_n(t['idx_close']) if t['idx_close'] else '—'} | "
                         f"{'🟢' if t['pnl'] > 0 else '🔴'} {_p(t['pnl'])} |")
            L.append("\n</details>\n")
    rules = (sm.get("sweep") or {}).get("hedge_rules") or []
    if rules:
        L.append("<details><summary>為什麼不是「一跌破月線就放空」？（各種空單規則回測比較）</summary>\n")
        L.append("| 空單規則 | 比例 | 30年年化 | 30年最大回撤 | 空單次數 | 勝率 | 被追繳 | 分段最大落差 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        chosen = (hs or {}).get("rule"), (hs or {}).get("ratio")
        for r in rules:
            star = "🏆 " if (r["rule"], float(r["ratio"])) == (chosen[0], float(chosen[1] or 1)) else ""
            L.append(f"| {star}{r['rule_short']} | {S.fmt_pct(r['ratio'])} | {_p(r.get('full_cagr'))} | {_p(r.get('full_mdd'), 0)} | "
                     f"{r.get('h_n', 0)} | {_p(r.get('h_win'), 0, False) if r.get('h_n') else '—'} | {r.get('forced', 0)} | {r['regret'] * 100:.1f} 點 |")
        L.append("\n<sub>台股空頭的反彈又急又猛：跌破均線就放空、站回就回補，常常空在低點、補在高點（勝率約三成，長期年化少 1～2%）。"
                 "回測較好的是只在「空頭擴大」（出場後再跌 25～30%）時才用空單保護。被追繳＝回測中保證金不足、被迫回補的次數。</sub>\n")
        L.append("</details>\n")
    return L


def _share_block(shr: dict) -> list[str]:
    """③ 左右側比例：表格＋說明。"""
    rows = (shr or {}).get("rows") or []
    if not rows:
        return []
    L = []
    ys = sorted({int(k.split("_")[1][:-1]) for r in rows for k, v in r.items() if k.startswith("cagr_") and v is not None})
    if not ys:
        return []
    lo, hi = ys[0], ys[-1]
    mid = 10 if 10 in ys else ys[len(ys) // 2]
    pref = float(shr.get("pref", 0.6))
    pick = shr.get("pick") if shr.get("applied") else None
    f = S.fmt_pct
    hedged = ""
    if shr.get("hedged") and (shr.get("hedge_rule") or "none") != "none":
        from . import hedge as H
        hedged = f"；以下數字已含{H.SPECS.get(shr.get('instrument', 'TMF'), {}).get('short', '微台')}空單避險（{H.rule_short(shr['hedge_rule'])}）"
    L.append(f"**③ 左右側比例**（空頭時資金分配：左側摸底 vs 右側確認{hedged}）\n")
    if pick is not None:
        same = abs(pick - pref) < 1e-9
        L.append(f"> 🏆 **左側 {f(pick)}／右側 {f(1 - pick)}**"
                 + ("（與原設定相同）" if same else f"（原設定 {f(pref)}／{f(1 - pref)}）") + "\n")
    else:
        L.append(f"> [!NOTE]\n> 資料只有 {shr.get('span_years')} 年（需 ≥ {shr.get('need_years')} 年），缺少 2000、2008 型長空頭樣本，"
                 f"**維持原設定 左側 {f(pref)}／右側 {f(1 - pref)}**；以現有資料最佳是左側 {f(shr.get('best_on_data') or pref)}"
                 "（只含 V 轉型空頭，偏樂觀）。GitHub Actions 取得完整歷史後會用同一規則自動重新判斷。\n")
    L.append(f"| 左側／右側 | {lo}年年化 | {mid}年年化 | {hi}年年化 | {hi}年最大回撤 | 訊號勝率 | 資金加權勝率 | 分段最大落差 |")
    L.append("|:---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        sh = float(r["share"])
        is_pick = pick is not None and abs(sh - pick) < 1e-9
        is_pref = abs(sh - pref) < 1e-9
        if not (abs(sh * 10 - round(sh * 10)) < 1e-6 or is_pick or is_pref):
            continue
        tag = "🏆 " if is_pick else ("📌 " if is_pref else "")
        L.append(f"| {tag}{f(sh)}／{f(1 - sh)} | {_p(r.get(f'cagr_{lo}y'))} | {_p(r.get(f'cagr_{mid}y'))} | "
                 f"{_p(r.get(f'cagr_{hi}y'))} | {_p(r.get(f'mdd_{hi}y'), 0)} | {_p(r.get(f'win_{hi}y'), 0, False)} | "
                 f"{_p(r.get('wwin'), 0, False)} | {r['regret'] * 100:.1f} 點 |")
    ph, pt = (shr.get("periods") or {}).get("h") or [], (shr.get("periods") or {}).get("t") or []
    seg = lambda ps: "／".join(f"{a[:4]}–{b[:4]}" for a, b in ps)  # noqa: E731
    L.append(f"\n<sub>📌＝原設定。比例只改每批金額、不改進出場時點，所以訊號勝率幾乎相同；差別在報酬與回撤："
             "V 轉型空頭左側多賺更多，長空頭（2000–01、2008）左側多跌更深。"
             f"選法：歷史切成兩段（{seg(ph)}）與三段（{seg(pt)}），每段與「該段最佳比例」的年化差距取最大值＝分段最大落差，"
             "選落差最小的比例（不押注下一次空頭是 V 轉還是長空；範圍 20%～80%，保留左右兩種買法）。</sub>\n")
    return L


def _chip_span(sm: dict) -> str:
    cy = float(sm.get("chip_years") or 0)
    return f"{int(sm.get('chip_days', round(cy * 245)))} 個交易日" if cy < 0.5 else f"{cy:.1f} 年"


def _pending_note(mk: str, mm: dict, summary: dict) -> str:
    """某市場尚無回測結果時的說明（為什麼沒有、什麼時候會有、怎麼立即執行）。"""
    sk = (summary.get("skipped") or {}).get(mk) or {}
    err = (summary.get("errors") or {}).get(mk)
    src = "Yahoo `^TWII` 1997 年起；失敗時改用 FinMind／證交所" if mk == "TW" else "Yahoo `^SOX`；失敗時改用 FRED"
    lines = []
    if err:
        lines.append(f"回測執行失敗：{err}。")
    elif sk.get("data_start"):
        lines.append(f"目前只有 {sk['data_start']} ~ {sk['data_end']}（{sk['span_years']} 年）的日K，"
                     f"少於回測需要的 {sk['need_years']} 年，所以先略過。")
    else:
        lines.append("目前沒有足夠的指數日K可回測。")
    lines.append(f"GitHub Actions 執行時會自動下載完整歷史（{src}），完成 3～30 年回測、組合最佳化與參數掃描，結果會出現在這裡。")
    lines.append("想立即執行：GitHub → **Actions** → **🧪 Backtest（回測＋組合最佳化）** → **Run workflow**。")
    lines.append("也可以把自己下載的歷史日K CSV（例如 Investing.com）上傳到 `data/import/`，下次執行時自動併入。")
    return "> [!NOTE]\n> " + "<br>\n> ".join(lines) + "\n"
