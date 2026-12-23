"""產生 README.md（GitHub 首頁即時看板）與圖表。"""
from __future__ import annotations

import math
import re
from datetime import datetime
from urllib.parse import quote

import pandas as pd

from . import strategy as S
from .config import IMG_DIR, ROOT, TZ_TW, load_selected

ALERT_ORDER = {"CAUTION": 0, "WARNING": 1, "IMPORTANT": 2, "NOTE": 3, "TIP": 4}
COLOR_HEX = {"green": "2E7D32", "yellow": "F9A825", "orange": "EF6C00", "red": "C62828", "blue": "1565C0"}
SIG = {"bull": "🟢", "bear": "🔴", "hot": "🟠", "cold": "🔵", "neutral": "⚪"}
KIND_ICON = {"exit": "🟥", "crash": "🚨", "trim": "🟧", "rebuy": "🟩", "left": "🟦", "right": "🟩", "bull": "✅",
             "lstop": "⛔", "rstop": "⛔"}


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
def make_charts(snap: dict, markets: set | None = None) -> dict:
    """近一年走勢圖；markets＝要重畫的市場（None＝全部）。回測圖已不放 README，不再產生。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = {}
    IMG_DIR.mkdir(parents=True, exist_ok=True)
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
                                               "lstop": "#4E342E", "rstop": "#6D4C41"}.get(lv["kind"], "#757575"),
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
    return files


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------
def _action_cell(s: dict, settings: dict) -> str:
    h = settings["holdings"][s["code"]]
    note = s.get("note")
    if s["action"] in ("SELL", "BUY"):
        amt = _money(s["amount"], s["currency"])
        verb = ("🔻 **可賣出 " if h.get("sell_only") else "🔻 **賣出 ") if s["action"] == "SELL" else "🔺 **買進 "
        return f"{verb}{s['qty_text']}**（約 {amt}）" + (f"<br><sub>{note}</sub>" if note else "")
    if note:
        return f"⏸️ {note}"
    if h.get("sell_only"):
        return "⏸️ 續抱（只賣不買）"
    return "⏸️ 續抱／不動作"


def _step_trade_txt(lv: dict) -> str:
    """下一步：這個價位觸發後，依你目前持股要買／賣的張數或股數（portfolio.step_trades 算好的）。"""
    t = lv.get("trade")
    if not t:
        return ""
    items = t.get("items") or []
    if items:
        sells = [x for x in items if x["action"] == "SELL"]
        xs = sells or items
        if sells:
            verb = "全部賣出" if lv["kind"] in ("exit", "crash") and all(x["all"] for x in sells) else "賣出"
        else:
            verb = "買進"
        body = "、".join(f"{x['code']} {x['qty_text']}" for x in xs)
        curs = {x["currency"] for x in xs}
        amt = sum(x["amount"] for x in xs if x["amount"] == x["amount"])
        extra = [f"約 {_money(amt, curs.pop())}"] if len(curs) == 1 and amt > 0 else []
        if not sells and t.get("scale", 1.0) < 0.999:
            extra.append("現金用完")
        return f"👉 **{verb} {body}**" + (f"（{'，'.join(extra)}）" if extra else "")
    a, x, why = t.get("after"), t.get("actual"), t.get("why")
    if why == "full":
        return "👉 不用買（已滿倉）"
    if why == "above":
        return f"👉 不用買（目標升至 {a:.0%}，你屆時約 {x:.0%}）"
    if why == "nocash":
        return f"👉 現金不足，買不到（目標升至 {a:.0%}，你屆時約 {x:.0%}）"
    if why == "below":
        return f"👉 不用賣（目標降至 {a:.0%}，你屆時約 {x:.0%}）"
    if why == "small":
        return f"👉 不用賣（幅度小於 {t.get('min_reb', 0.04):.0%}）"
    if why == "align_small":
        return "👉 不用動作"
    return ""


def _lv_action(lv: dict) -> str:
    """關鍵價位表的動作欄：模型動作＋（換行）依你目前持股估算的張數／股數。"""
    tt = _step_trade_txt(lv)
    return lv["action"] + (f"<br>{tt}" if tt else "")


def _live_tag(m: dict) -> str:
    lv = m.get("live")
    return f"（⏳盤中 {_n(lv['price'])}，{_p(lv['chg_pct'], 2)}）" if lv else ""


def _timing_block(mks: dict, hold: bool = False, days: int = 3) -> list[str]:
    """訊號日 → 操作日：每個市場「依哪一天收盤的訊號、在哪個時段操作」。"""
    rows = []
    for mk, m in mks.items():
        ns = m.get("next_session")
        if not ns:
            continue
        sd = m["date"][5:].replace("-", "/") + ("（美東）" if mk == "US" else " ")
        now = "　👈 **現在就是這個時段**" if ns.get("state") == "open" else ""
        rows.append(f"| {m['flag']} {m['index_name']} | {sd}收盤 | **{ns['text']}**{now} |")
    if not rows:
        return []
    return ["**⏰ 什麼時候操作？**（訊號用收盤價確認 → 下一個交易時段才下單）\n",
            "| 市場 | 依據（訊號日） | 👉 操作時段（操作日） |", "|---|---|---|", *rows,
            "\n<sub>回測也假設「訊號日的下一個交易日收盤成交」，所以回測數字已包含這一天的落差；當天任何時間下單都可以。"
            + (f"錯過那一天也不會漏：賣出訊號會在上表保留 {days} 個交易日（在 transactions.yaml 記錄賣出後就消失），"
               "需要買進的提示會一直保留到你補足。" if hold else
               "錯過那一天也不會漏：上表會一直比對模型目標和你的實際持股，直到你在 transactions.yaml 記錄成交。") +
            "台北 09:00 更新時台股可能剛開盤、23:00／23:30 更新時美股在盤中：盤中價格只拿來估算張數和預警，不改變訊號。</sub>\n"]


def build_readme(settings: dict, snap: dict, summary: dict | None, charts: dict) -> str:
    now = datetime.now(TZ_TW).strftime("%Y-%m-%d %H:%M")
    app = settings.get("app", {})
    mks = snap["markets"]
    L = []
    L.append("<!-- 本檔由系統自動產生（python -m monitor update），請勿手動編輯；設定請改 config/settings.yaml -->")
    L.append('<div align="center">\n')
    L.append(f"# 📊 {app.get('title', '台股美股監測系統')}\n")
    dates = "　｜　".join(f"{m['flag']} {m['index_name']}收盤資料至 **{m['date']}**{_live_tag(m)}" for m in mks.values())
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
                     f"{_action_cell(s, settings)} |")
            continue
        L.append(f"| {m['flag'] if m else ''} **{s['code']}** {h['name']}（看{basis}） | {stt} | **{s['target_pct']:.0%}** "
                 f"| {s['actual_pct']:.0%} | {_action_cell(s, settings)} |")
    hg = snap.get("hedge")
    if hg and not hg.get("error"):
        m = mks.get((settings.get("futures") or {}).get("market", "TW"))
        L.append(f"| {m['flag'] if m else ''} **{hg['short_name']}空單（{hg['instrument']}）** 避險 00685L（看{m['index_name'] if m else '加權指數'}） "
                 f"| {hg['status']['emoji']} {hg['status']['title']} | 空單 **{hg['target']} 口** | {hg['current']} 口 | {_hedge_cell(hg)} |")
    L.append("")
    hold = any(s.get("mode") == "hold" for s in snap["suggestions"])
    days = int((settings.get("action") or {}).get("sell_alert_days", 3))
    L.append("<sub>部位% = 資金池（持股市值＋該池現金）已投入的比例。台股池 = 00685L＋台股現金；美股池 = SOXL＋MUU＋美股現金"
             "（兩檔依 settings.yaml 的 sleeve_weight 分配）。差距小於 4% 不建議交易。"
             + (f"持股高於模型目標時顯示「續抱」，不催你減碼；只有出現賣出訊號（訊號後 {days} 個交易日內，記錄賣出後就消失，"
                "賣出幅度＝訊號讓模型目標下降的比例）或低於目標需要買進時才提示。想改回每天對齊模型：settings.yaml 的 action 加一行 "
                "`above_target: align`。" if hold else "") + "</sub>\n")
    L.extend(_timing_block(mks, hold, days))

    for mk, m in mks.items():
        lines = [f"**{m['flag']} {m['name']}｜{m['index_name']} {_n(m['close'])}（{_p(m['chg_pct'], 2)}）→ "
                 f"{m['status']['emoji']} {m['status']['title']}，模型目標部位 {m['target']:.0%}**"]
        ns = m.get("next_session") or {}
        if m["today_events"]:
            lines.append(f"🆕 {m['date']}{'（美東）' if mk == 'US' else ' '}收盤新訊號："
                         + "、".join(e["label"] for e in m["today_events"])
                         + (f" → 👉 {ns['text']} 操作" if ns else ""))
        else:
            lines.append(f"{m['date']}{'（美東）' if mk == 'US' else ' '}收盤無新訊號，維持目標部位。")
        lv = m.get("live")
        if lv:
            lines.append(f"⏳ 盤中（台北 {lv['time']} 擷取，報價可能延遲）{m['index_name']} {_n(lv['price'])}"
                         f"（{_p(lv['chg_pct'], 2)}）：訊號以收盤為準，盤中不改變上面的建議。")
            if lv["events"]:
                lines.append("⚡ 若收盤維持在這個價位，將觸發：" + "、".join(e["label"] for e in lv["events"])
                             + "（收盤確認後，下一個交易日才操作）")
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
        nxt = [lv for lv in m["levels"] if lv["kind"] in ("left", "right", "bull", "exit", "crash", "trim", "lstop", "rstop")]
        if nxt:
            qmode = next((lv["trade"].get("mode") for lv in nxt if lv.get("trade")), None)
            lines.append("**下一步**（收盤觸發 → 下一個交易日操作"
                         + {"hold": "；👉 張數／股數依你目前持股、按觸發價估算，當天以上表建議動作為準",
                            "align": "；👉 張數／股數＝這一步的模型加減碼量（假設已照上表對齊模型），按觸發價估算"}.get(qmode, "")
                         + "）：")
            for lv in nxt[:5]:
                tt = _step_trade_txt(lv)
                lines.append(f"　{KIND_ICON.get(lv['kind'], '•')} {lv['label'].split('：')[0]}"
                             + (f" {_n(lv['price'])}（{_p(lv['dist'])}）" if lv["price"] else "")
                             + f" → {lv['action']}" + (f" ➜ {tt}" if tt else ""))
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
    for t in _lock_notes(settings, summary):  # 策略還沒鎖定時才提醒（之後可能再最佳化一次）
        warns.append((3, "NOTE", t))
    if warns:
        L.append("### ⚠️ 注意事項\n")
        warns.sort()
        for lvl in ("CAUTION", "WARNING", "IMPORTANT", "NOTE"):
            items = [t for _, l, t in warns if l == lvl]
            if items:
                L.append(_alert(lvl, ["- " + t for t in items]))

    # ---------------- 期貨空單避險 ----------------
    L.extend(_hedge_section(settings, snap))

    # ---------------- 關鍵價位 ----------------
    L.append("## 🎯 關鍵價位（收盤確認才算數）\n")
    for mk, m in mks.items():
        L.append(f"### {m['flag']} {m['index_name']}　{_n(m['close'])}　{_p(m['chg_pct'], 2)}　"
                 f"（5日 {_p(m['ret5'])}｜20日 {_p(m['ret20'])}）\n")
        L.append("| | 價位 | 距現價 | 觸發條件 | 動作" + ("（👉 依你目前持股估算）" if any(lv.get("trade") for lv in m["levels"]) else "") + " |")
        L.append("|:---:|---:|---:|---|---|")
        rows = [lv for lv in m["levels"] if lv["price"]]
        placed = False
        for lv in rows:
            if not placed and lv["price"] < m["close"]:
                L.append(f"| ➡️ | **{_n(m['close'])}** | 現價 | — | — |")
                placed = True
            L.append(f"| {KIND_ICON.get(lv['kind'], '•')} | {_n(lv['price'])} | {_p(lv['dist'])} | {lv['label']} | {_lv_action(lv)} |")
        if not placed:
            L.append(f"| ➡️ | **{_n(m['close'])}** | 現價 | — | — |")
        for lv in m["levels"]:
            if not lv["price"]:
                L.append(f"| {KIND_ICON.get(lv['kind'], '•')} | — | — | {lv['label']} | {_lv_action(lv)} |")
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

    # ---------------- RSU（只顯示下一次，完整時程收摺） ----------------
    v = snap["vests"]
    if len(v):
        today = pd.Timestamp(datetime.now(TZ_TW).date())
        r0 = v.iloc[0]
        n0, tot = int(r0["shares"]), int(v["shares"].sum())
        L.append("## 📅 MU RSU 歸屬（到期自動加入持股）\n")
        L.append(f"下次：**{r0['vest_date']:%Y-%m-%d}　{n0} 股**（{(r0['vest_date'] - today).days} 天後）"
                 + (f"　｜　之後還有 {len(v) - 1} 次、共 {tot - n0} 股" if len(v) > 1 else "") + "\n")
        L.append("<details><summary>完整時程</summary>\n")
        L.append("| 歸屬日 | 股數 | 距今 |")
        L.append("|---|---:|---:|")
        for _, r in v.iterrows():
            L.append(f"| {r['vest_date']:%Y-%m-%d} | {int(r['shares'])} | {(r['vest_date'] - today).days} 天 |")
        L.append("\n<sub>完整時程：`config/settings.yaml` 的 `rsu.schedule`。MU 規則：只賣不買；費半轉空頭防守時建議賣出。</sub>\n")
        L.append("</details>\n")

    # ---------------- 近期訊號 ----------------
    L.append("## 📜 近期模型訊號\n")
    L.append("| 訊號日（收盤確認） | 👉 操作日 | 市場 | 訊號 | 指數（訊號日收盤） | 部位變化 |")
    L.append("|---|---|---|---|---:|---|")
    evs = []
    for mk, m in mks.items():
        for e in m["events"]:
            evs.append((e["date"], m, e))
    for d, m, e in sorted(evs, key=lambda x: x[0], reverse=True)[:14]:
        ex = e.get("exec_date")
        ns = m.get("next_session") or {}
        ex_txt = ex if ex else f"⏭️ **{ns.get('short', '下一個交易日')}**"
        L.append(f"| {d} | {ex_txt} | {m['flag']} | {e['label']} | {_n(e['index_close'])} | {e['before']:.0%} → **{e['after']:.0%}** |")
    L.append("\n<sub>訊號日＝收盤價確認訊號的那天（🇺🇸 是美東日期，台北時間隔天清晨才收盤）；操作日＝下一個交易日（⏭️＝還沒到，遇休市順延）。"
             "回測一律以操作日收盤價成交，所以回測的報酬與勝率已經包含這一天的落差。</sub>\n")

    # ---------------- 更多資訊（全部收摺，點開才顯示） ----------------
    L.append("## 📂 更多資訊（點開查看）\n")
    L.append("✍️ **下單後記一筆**：打開 [`data/transactions.yaml`](data/transactions.yaml) → 右上角 ✏️ → 最下面加一行 → "
             "**Commit changes**，約 1～3 分鐘後 README 自動重算。\n")
    shown = [mk for mk in mks if mk in charts]
    if shown:
        L.append("<details><summary>📈 走勢圖（近一年；紅底＝空頭防守、▲買進 ▼賣出、虛線＝關鍵價位）</summary>\n")
        for mk in shown:
            L.append(f"![{mk}](docs/img/chart_{mk}.png)\n")
        L.append("</details>\n")
    L.append("<details><summary>✍️ 記錄格式與範例（買賣、微台空單、存提現金、RSU）</summary>\n")
    L.append("每行格式：`  - 日期, 代號, 動作, 數量, 價格, 手續費, 備註`（Actions 分頁可看重算進度）\n")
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
    L.append("</details>\n")
    L.extend(_strategy_section(settings, summary))
    st_list = snap.get("status") or []
    n_warn = sum(1 for lvl, _ in st_list if lvl != "info")
    L.append(f"<details><summary>⚙️ 資料來源狀態（{'⚠️ ' + str(n_warn) + ' 項提醒' if n_warn else '✅ 正常'}）</summary>\n")
    if st_list:
        for lvl, msg in st_list:
            L.append(f"- {'⚠️' if lvl != 'info' else 'ℹ️'} {msg}")
    else:
        L.append("- ✅ 所有資料來源正常")
    L.append("\n價格：Yahoo Finance（備援 FRED／證交所）｜籌碼：FinMind、證交所、期交所｜總經：FRED\n")
    L.append("</details>\n")
    L.append("📘 部署與設定：[docs/SETUP.md](docs/SETUP.md)　｜　🧭 策略邏輯與回測假設：[docs/STRATEGY.md](docs/STRATEGY.md)\n")
    L.append("---\n<sub>⚠️ 本系統為個人研究工具，依使用者設定的規則與歷史回測產生訊號，不保證未來績效，亦非投資建議。"
             "槓桿 ETF 波動與耗損極大，請自行評估風險。</sub>\n")
    return "\n".join(L)


def write_readme(text: str) -> None:
    (ROOT / "README.md").write_text(flag_images(text), encoding="utf-8")


# ----------------------------------------------------------------------------
# 國旗小圖：Windows 的表情符號字型沒有國旗（🇹🇼 會顯示成「TW」兩個字母），
# README 裡的國旗改用 docs/img/flag_XX.png 小圖，電腦、手機都看得到。
# ----------------------------------------------------------------------------
_FLAG_RE = re.compile("[\U0001F1E6-\U0001F1FF]{2}")
FLAG_HEIGHT = 16  # README 顯示高度（約一個字高）


def _flag_code(flag: str) -> str:
    return "".join(chr(ord(c) - 0x1F1E6 + ord("A")) for c in flag)


def _draw_flag(code: str, h: int = 48):
    """畫國旗（3:2，先放大 4 倍畫再縮小，邊緣平滑）。只支援 TW、US，其他回傳 None。"""
    from PIL import Image, ImageDraw

    s = 4
    W, H = int(h * 1.5) * s, h * s
    if code == "TW":
        blue = (0, 0, 149)
        im = Image.new("RGB", (W, H), (254, 0, 0))
        d = ImageDraw.Draw(im)
        cw, ch = W / 2, H / 2
        d.rectangle([0, 0, cw, ch], fill=blue)
        cx, cy, R = cw / 2, ch / 2, cw / 4          # 白日：12 道光芒＋藍色光環＋白色圓心
        pts = []
        for k in range(24):
            a = math.pi / 2 + k * math.pi / 12
            r = R if k % 2 == 0 else R * 0.53
            pts.append((cx + r * math.cos(a), cy - r * math.sin(a)))
        d.polygon(pts, fill="white")
        for r, col in ((R * 34 / 60, blue), (R * 30 / 60, "white")):
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    elif code == "US":
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im)
        sh = H / 13
        for i in range(0, 13, 2):                    # 13 道紅白條紋
            d.rectangle([0, i * sh, W, (i + 1) * sh], fill=(178, 34, 52))
        cw, ch = W * 0.4, sh * 7
        d.rectangle([0, 0, cw, ch], fill=(60, 59, 110))
        for row in range(9):                         # 50 顆星（6、5 交錯共 9 排）
            for col in range(6 if row % 2 == 0 else 5):
                x = cw * (2 * col + (1 if row % 2 == 0 else 2)) / 12
                y = ch * (row + 1) / 10
                r = sh * 0.35
                d.ellipse([x - r, y - r, x + r, y + r], fill="white")
    else:
        return None
    resample = getattr(Image, "Resampling", Image).LANCZOS
    return im.resize((W // s, H // s), resample)


def ensure_flags(codes) -> set:
    """確保 docs/img/flag_XX.png 存在（被刪掉會自動重畫），回傳可用的國旗代碼。"""
    ok = set()
    for code in sorted(set(codes)):
        p = IMG_DIR / f"flag_{code}.png"
        if not p.exists():
            try:
                im = _draw_flag(code)
                if im is None:
                    continue
                IMG_DIR.mkdir(parents=True, exist_ok=True)
                im.save(p, optimize=True)
            except Exception as e:  # noqa: BLE001 — 畫不出來就保留原本的國旗符號
                print(f"⚠️ 國旗小圖 {code} 產生失敗：{e}", flush=True)
                continue
        ok.add(code)
    return ok


def flag_images(text: str) -> str:
    """把 README 裡的國旗符號換成小圖（程式碼區塊內不換）。"""
    have = ensure_flags(_flag_code(f) for f in _FLAG_RE.findall(text))
    if not have:
        return text

    def conv(seg: str) -> str:
        def rep(m):
            code = _flag_code(m.group(0))
            if code not in have:
                return m.group(0)
            return f'<img src="docs/img/flag_{code}.png" height="{FLAG_HEIGHT}" align="absmiddle" alt="{code}">'
        return _FLAG_RE.sub(rep, seg)

    parts = re.split(r"(```.*?```|`[^`\n]*`)", text, flags=re.S)
    return "".join(p if i % 2 else conv(p) for i, p in enumerate(parts))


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


def _hedge_section(settings: dict, snap: dict) -> list[str]:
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
        lines.append(f"👉 台股收盤確認後，在接下來的期貨交易時段（夜盤 15:00～隔天 05:00，或下一個交易日日盤 08:45～13:45）"
                     f"做空 {hg['near']['label']} {nm} {hg['delta']} 口，成交後在 `data/transactions.yaml` 記一筆 SHORT。")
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
    return L


def _chip_span(sm: dict) -> str:
    has_min = sm.get("chip_years_min") is not None
    cy = float((sm.get("chip_years_min") if has_min else sm.get("chip_years")) or 0)
    if cy >= 0.5:
        return f"{cy:.1f} 年"
    d = sm.get("chip_days_min") if has_min else sm.get("chip_days")
    return f"{int(d if d is not None else round(cy * 245))} 個交易日"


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
    lines.append(f"GitHub Actions 執行時會自動下載完整歷史（{src}），完成 3～30 年回測與組合最佳化，結果會出現在這裡。")
    lines.append("想立即執行：GitHub → **Actions** → **📊 台股美股監測（自動更新 README）** → **Run workflow**（backtest 填 `force`）。")
    lines.append("也可以把自己下載的歷史日K CSV（例如 Investing.com）上傳到 `data/import/`，下次執行時自動併入。")
    return "> [!NOTE]\n> " + "<br>\n> ".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 策略鎖定狀態＋回測摘要（收摺在 README 最下方）
# ---------------------------------------------------------------------------
def _lock_state(settings: dict, mk: str) -> dict:
    """策略是否已鎖定（與回測的鎖定規則一致：台股另需三種籌碼都夠長）。"""
    from . import backtest as B  # 延遲匯入：產生 README 時才需要

    sel = load_selected().get(mk) or {}
    return {"locked": B.is_locked(settings, mk, sel), "since": (sel.get("selected_at") or "")[:10]}


def _lock_notes(settings: dict, summary: dict | None) -> list[str]:
    """還沒鎖定的市場 → 注意事項提醒「之後可能再最佳化一次」；全部鎖定後就不再顯示。"""
    if not settings["backtest"].get("auto_apply", True):
        return []
    need = min(settings["backtest"]["windows_years"])
    out = []
    for mk, mm in settings["markets"].items():
        if _lock_state(settings, mk)["locked"]:
            continue
        sm = ((summary or {}).get("markets") or {}).get(mk) or {}
        head = f"{mm['flag']} {mm['index_name']}策略尚未鎖定："
        if not sm:
            out.append(head + "回測還沒完成，暫用預設組合；GitHub Actions 跑完回測後會自動最佳化並鎖定。")
        elif not sm.get("full_history"):
            out.append(head + f"歷史資料只有 {sm.get('span_years')} 年（未滿 30 年），取得完整歷史後會自動再最佳化一次並鎖定，"
                       "組合可能小幅調整。")
        elif sm.get("chips_included") is False:
            out.append(head + f"籌碼資料（外資買賣超／外資台指期／融資）最短只有 {_chip_span(sm)}（需 ≥ {need} 年），"
                       "補齊後會自動再最佳化一次並鎖定，組合可能小幅調整（不用改程式）。")
        else:
            out.append(head + "下次回測會自動最佳化並鎖定。")
    return out


def _strategy_section(settings: dict, summary: dict | None) -> list[str]:
    """使用中的策略規則＋回測摘要，整段收摺；參數掃描等完整數字留在 backtest_results/。"""
    from . import hedge as H

    sms = (summary or {}).get("markets") or {}
    tags = []
    for mk, mm in settings["markets"].items():
        if _lock_state(settings, mk)["locked"]:
            tags.append(f"{mm['flag']} 🔒 已鎖定")
        else:
            tags.append(f"{mm['flag']} " + ("🔄 未鎖定" if mk in sms else "⏳ 尚未回測"))
    L = [f"<details><summary>🧭 使用中的策略與回測（{'｜'.join(tags)}）</summary>\n"]
    if not sms:
        L.append("> [!NOTE]\n> 回測尚未執行。GitHub Actions 第一次執行時會自動下載 30 年資料並完成回測與組合最佳化。\n")
        L.append("</details>\n")
        return L
    act = S.ActionCfg.from_settings(settings)
    steps = int(settings.get("action", {}).get("left_steps", 3))
    for mk, mm in settings["markets"].items():
        sm = sms.get(mk)
        title = f"**{mm['flag']} {mm['index_name']} → {mm['proxy']['symbol']}（{mm['proxy']['leverage']} 倍）**"
        if not sm:
            L.append(title + "\n")
            L.append(_pending_note(mk, mm, summary))
            continue
        ls = _lock_state(settings, mk)
        lock = f"🔒 {ls['since']} 起鎖定" if ls["locked"] else "🔄 尚未鎖定"
        L.append(f"{title}　資料 {sm['data_start']} ~ {sm['data_end']}（{sm['span_years']} 年）｜{lock}\n")
        L.append("| 規則 | 設定 |")
        L.append("|---|---|")
        for k_, v_ in S.describe_combo(sm["combo"], mm["thresholds"], steps, act):
            L.append(f"| {k_} | {v_} |")
        L.append("")
        hs = sm.get("hedge") or {}
        hedged = bool(hs.get("windows")) and (hs.get("rule") or "none") != "none"
        hw = {w["years"]: w for w in hs.get("windows", [])} if hedged else {}
        tag = "（含避險）" if hedged else ""
        L.append(f"| 期間 | 策略年化{tag} | 買進持有年化 | 策略最大回撤{tag} | 持有最大回撤 | 訊號勝率 |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for w in sm["windows"]:
            if not w.get("available"):
                L.append(f"| {w['years']} 年 | ⏳ 資料不足 | | | | |")
                continue
            h = hw.get(w["years"]) or {}
            cg = h["cagr"] if h.get("available") else w["cagr"]
            dd = h["mdd"] if h.get("available") else w["mdd"]
            L.append(f"| {w['years']} 年 | {'🟢' if cg > w['bh_cagr'] else '🔴'} **{_p(cg)}** | {_p(w['bh_cagr'])} | "
                     f"{_p(dd, 0)} | {_p(w['bh_mdd'], 0)} | {_p(w['win_rate'], 0, False)} |")
        notes = []
        ok = [w for w in sm["windows"] if w.get("available")]
        if hedged and ok:
            w = ok[-1]
            nm = H.SPECS.get(hs.get("instrument", "TMF"), {}).get("short", "微台")
            notes.append(f"台股數字已含{nm}空單避險（{hs.get('rule_short', '')}）；不避險時 {w['years']} 年年化 {_p(w['cagr'])}、"
                         f"最大回撤 {_p(w['mdd'], 0)}。")
            st_ = hs.get("stats") or {}
            if st_.get("n"):
                notes.append(f"空單全期 {st_['n']} 次、勝率 {_p(st_['win_rate'], 0, False)}，"
                             f"持有空單的時間約占 {_p(hs.get('time_hedged'), 1, False)}。")
        muu = [w for w in sm.get("muu_windows") or [] if w.get("available")]
        if muu:
            w = muu[-1]
            notes.append(f"MUU（美光 2 倍）用同一套費半訊號：{w['years']} 年年化 {_p(w['cagr'])}（持有 {_p(w['bh_cagr'])}）、"
                         f"最大回撤 {_p(w['mdd'], 0)}（持有 {_p(w['bh_mdd'], 0)}）。")
        if sm.get("manual"):
            notes.append(f"{sm['manual'][0]} ~ {sm['manual'][1]} 使用 data/import 的自備 CSV。")
        if sm.get("chips_from"):
            notes.append(f"籌碼資料自 {sm['chips_from']} 起（更早期間籌碼濾網視為中性）。")
        L.append(("\n<sub>" + "".join(notes) + "</sub>\n") if notes else "")
        if sm.get("stale"):
            err = (summary.get("errors") or {}).get(mk)
            L.append("> [!WARNING]\n> 這次回測沒有完成" + (f"（{err}）" if err else "（資料暫時不足）")
                     + "，以上沿用上一次的結果；下次排程會自動重跑（不影響每天的操作建議）。\n")
    L.append(f"<sub>回測時間：{summary.get('generated_at', '—')}｜槓桿 ETF 以「指數日報酬 × 槓桿 − 費用 − 融資成本」模擬；"
             "收盤確認訊號、下一個交易日收盤成交；訊號勝率＝買進後 20 日上漲／賣出後 20 日下跌的比例。"
             "🔒 鎖定後每週重跑回測只更新數字、不會換策略。完整數字（各組合排名、調節比例／左側間距／左右側比例掃描、"
             "空單規則比較）在 `backtest_results/` 資料夾。</sub>\n")
    L.append("</details>\n")
    return L
