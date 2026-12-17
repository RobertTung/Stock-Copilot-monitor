# -*- coding: utf-8 -*-
"""
台美槓桿 ETF 趨勢監測系統 v3.4 (Streamlit 畫面)
執行：streamlit run app.py    手機與電腦用瀏覽器開同一個網址即可；不需要重播，打開就看得到最新建議。
v3.4：所有交易邏輯都固定成回測報酬最高的組合，畫面上沒有任何開關（避免手誤）。
你的起始持股與 MU vest 時程寫在 my_plan.py（轉換計畫用）；ETF 建議以「目標佔比 %」表示，微台以口數、MU 以股數表示。
"""
import inspect

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import chips as C
import strategy as S

try:
    import my_plan as PLAN          # 起始持股與 vest 時程（沒有這個檔案時就只顯示模型建議）
except ImportError:
    PLAN = None

st.set_page_config(page_title="台美槓桿ETF監測 v3.4", page_icon="📊", layout="wide")

# --------------------------------------------------------------------------- 小工具
def show_chart(fig):
    if "use_container_width" in inspect.signature(st.plotly_chart).parameters:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.plotly_chart(fig, width="stretch")


def show_df(df, hide_index=False):
    params = inspect.signature(st.dataframe).parameters
    kw = {"hide_index": True} if hide_index and "hide_index" in params else {}
    if "use_container_width" in params:
        st.dataframe(df, use_container_width=True, **kw)
    else:
        st.dataframe(df, width="stretch", **kw)


def add_marks(fig, df, y, marks):
    """在圖上標出事件（調節/買回/摸底/W 底）。marks: [(事件代碼開頭, 名稱, 符號, 顏色)]"""
    codes = df["ev"].fillna("").str.split(",")
    for code, name, sym, color in marks:
        m = codes.apply(lambda cs: any(c.startswith(code) for c in cs)).to_numpy(bool)
        if m.any():
            fig.add_trace(go.Scatter(x=df.index[m], y=y[m], name=name, mode="markers",
                                     marker=dict(symbol=sym, size=11, color=color, line=dict(width=1, color="white"))))


def pct(x, d=0):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def dstr(d):
    return pd.Timestamp(d).strftime("%Y/%m/%d")


# --------------------------------------------------------------------------- 資料（報價快取 5 分鐘、籌碼 30 分鐘；抓不到時先顯示上一次成功的資料）
@st.cache_data(ttl=300, show_spinner="下載最新報價中…")
def get_data():
    data, errors = S.fetch_all()
    return data, errors, pd.Timestamp.now(tz="Asia/Taipei")


@st.cache_data(ttl=1800, show_spinner="下載台股籌碼資料中…")
def get_chips():
    out, errors = C.fetch_tw_chips()
    return out, errors, pd.Timestamp.now(tz="Asia/Taipei")


@st.cache_resource
def last_good():
    return {}


# --------------------------------------------------------------------------- 固定設定（v3.4：回測報酬最高的組合，沒有開關）
p = S.Params(hedge_lots=int(getattr(PLAN, "HEDGE_LOTS", 1)))

h1, h2 = st.columns([5, 1])
h1.title("📊 台美槓桿 ETF 趨勢監測 v3.4")
if h2.button("🔄 重新抓取報價"):
    get_data.clear()        # 只清即時資料快取
    get_chips.clear()
    st.rerun()
st.caption("規則已固定為回測報酬最高的組合，沒有需要設定的選項。費半 200 日線 ±4% 判斷多空；空頭時跌深分批承接＋訊號摸底＋W 底；"
           "SOXL 波動目標 30%、RSI 背離調節、盤整調節、翻多分批進場；費半與美光都多頭時一半放 MUU；"
           "MU (RSU/ESPP) 過熱賣 1/3、轉空全部賣；確認空頭才放空微台。收盤後出訊號、下一個交易日執行。")


# --------------------------------------------------------------------------- 取資料（失敗時明確報錯，不顯示假綠燈）
try:
    data, errors, fetched_at = get_data()
    last_good().update(data=data, errors=errors, fetched_at=fetched_at)
except S.DataError as e:
    lg = last_good()
    if not lg:
        st.error(f"❌ 無法取得必要報價，今天的建議無法產生。\n\n{e}\n\n請稍後按上方的「🔄 重新抓取報價」。")
        st.stop()
    data, errors, fetched_at = lg["data"], lg["errors"], lg["fetched_at"]
    st.warning(f"⚠️ 報價來源暫時連不上 ({e})。下面先顯示台北時間 {fetched_at:%m/%d %H:%M} 取得的資料，"
               "請稍後按上方的「🔄 重新抓取報價」。")

if errors:
    st.warning("⚠️ 部分資料抓取失敗（不影響核心訊號，但相關欄位會空白或改用模擬值）：\n\n"
               + "\n".join(f"- {v}" for v in errors.values()))

try:
    res = S.compute(data, p)
except Exception as e:  # 資料太短或格式異常
    st.error(f"❌ 計算建議時發生錯誤：{e}。請稍後重新抓取報價。")
    st.stop()

prev = None
if res["sox_live"] is not None or res["tw_live"] is not None or len(res["tw_pending"]):
    try:
        prev = S.compute(data, p, include_live=True)
    except Exception:
        prev = None

a685, asx, ah = res["a685"], res["asx"], res["hedge"]
amuu, mua, muf = res.get("amuu"), S.mu_advice(res), res.get("mu")
twf, usf = res["tw"], res["us"]
tw_date, us_date = twf.index[-1].date(), usf.index[-1].date()
nxt_tw = (pd.Timestamp(tw_date) + pd.offsets.BDay(1)).date()
nxt_us = (pd.Timestamp(us_date) + pd.offsets.BDay(1)).date()
snap = S.market_snapshot(res, data)
events = S.signal_log(res, 15)

trans = S.transition_plan(res, PLAN)
mup = S.mu_plan(res, PLAN, trans)
tw_st = trans["tw"]["status"] if trans else "done"
us_st = trans["us"]["status"] if trans else "done"
lots = p.hedge_lots
amuu_t = float(amuu["target"]) if amuu is not None else 0.0


def tw_trigger_txt():
    return "費半翻多" if int(twf["state"].iloc[-1]) == 1 else f"加權收盤站上季線 {trans['tw']['level']:,.0f}"


def us_trigger_txt():
    return "費半翻多" if int(usf["state"].iloc[-1]) == 1 else f"費半收盤站上季線 {trans['us']['level']:,.0f}"


tab1, tab2, tab3, tab4 = st.tabs(["📌 今日建議", "📈 趨勢圖", "🧪 回測驗證", "📘 規則說明"])

# --------------------------------------------------------------------------- 分頁 1：今日建議
with tab1:
    when_tw = f"台股 {tw_date:%m/%d} 收盤訊號 → **{nxt_tw:%m/%d}（下一個台股交易日）執行**"
    when_us = f"美股 {us_date:%m/%d} 收盤訊號 → **美股 {nxt_us:%m/%d} 交易時段（台北時間晚上）執行**"
    acts = []
    if tw_st == "signal" and a685["target"] < 0.995:
        acts.append(f"TW **00685L：減碼至 {pct(a685['target'])}**（轉換計畫：滿倉 → 模型目標） — {tw_trigger_txt()}｜{when_tw}")
    elif tw_st == "done" and a685["kind"] in ("entry", "add", "reduce", "exit"):
        why = "；".join(S.describe_events(twf["ev"].iloc[-1], twf.iloc[-1], "00685l", p)) or "漲跌佔比偏離超過門檻"
        acts.append(f"TW **00685L：{S.action_text(a685, '00685l', p, with_when=False)}** — {why}｜{when_tw}")
    if ah["kind"] in ("open", "close"):
        acts.append(f"🔴 **微台：{ah['action'].replace('（下一個台股交易日）', '')}**｜{when_tw}")
    elif trans is not None and ah["on"] and int(getattr(PLAN, "START_HEDGE_LOTS", 0)) < lots \
            and pd.Timestamp(tw_date) <= trans["start"] + pd.Timedelta(days=7):
        acts.append(f"🔴 **微台：放空 {lots} 口**（轉換計畫：模型從 {dstr(S.hedge_since(twf))} 起持有空單，你起始 0 口；已經放空就不用再做）"
                    f"｜{when_tw}")
    if us_st == "signal":
        acts.append(f"US **SOXL 調到 {pct(asx['target'])}、MUU 調到 {pct(amuu_t)}**（轉換計畫：滿倉 → 模型目標） — "
                    f"{us_trigger_txt()}｜{when_us}")
    elif us_st == "done":
        if asx["kind"] in ("entry", "add", "reduce", "exit"):
            why = "；".join(S.describe_events(usf["ev"].iloc[-1], usf.iloc[-1], "soxl", p)) or f"費半波動 {usf['vol'].iloc[-1]:.0%}，佔比偏離超過門檻"
            acts.append(f"US **SOXL：{S.action_text(asx, 'soxl', p, with_when=False)}** — {why}｜{when_us}")
        if amuu is not None and amuu["kind"] in ("entry", "add", "reduce", "exit"):
            why = "；".join(t for _, t in S.describe_mu_events(muf["ev"].iloc[-1], muf.iloc[-1], p) if "MUU" in _) \
                or "漲跌佔比偏離超過門檻"
            acts.append(f"US **MUU：{S.action_text(amuu, 'muu', p, with_when=False)}** — {why}｜{when_us}")
    if mup is not None and mup["pending"] is not None:
        kind, n = mup["pending"]
        why = mua["why"] if mua is not None and mua.get("why") else ("費半或美光空頭" if kind == "all" else "美光過熱")
        acts.append(f"🟡 **MU：賣出 {n} 股**（{'全部' if kind == 'all' else '1/3'}，賣完剩 {mup['shares'] - n} 股；錢轉入美股交易資金）"
                    f" — {why}｜{when_us}")
    elif mup is None and mua is not None and mua["kind"] in ("sell_all", "sell_part"):
        acts.append(f"🟡 **MU：{mua['action']}** — {mua['why']}｜{when_us}")
    if acts:
        st.error("⚠️ **需要動作**\n\n" + "\n".join(f"- {x}" for x in acts))
    else:
        last_txt = (f"最近一次訊號：{events['訊號日'].iloc[0]} {events['標的'].iloc[0]}，{events['內容'].iloc[0]}。"
                    if len(events) else "")
        st.success(f"✅ **今天不需要動作**：維持下表配置即可（台股訊號日 {tw_date}、美股訊號日 {us_date}）。{last_txt}")

    # ---- 轉換計畫（從你的實際持股轉到模型；完成後自動消失）
    if trans is not None and (tw_st != "done" or us_st != "done"):
        lines = []
        tt, tu = trans["tw"], trans["us"]
        if tw_st == "waiting":
            lines.append(f"TW **00685L：先續抱 100%**（模型目標 {pct(a685['target'])}，不在低檔追殺）。"
                         f"加權收盤站上季線 **{tt['level']:,.0f}**（距今 {tt['level'] / tt['close'] - 1:+.1%}）或費半翻多 → "
                         f"下一個台股交易日把 00685L 減到當時的模型目標。")
        elif tw_st == "signal" and a685["target"] >= 0.995:
            lines.append(f"TW 00685L：✅ 今天收盤轉換完成（{tw_trigger_txt()}），模型目標也是 100%，不用動作，之後照模型。")
        elif tw_st == "signal":
            lines.append(f"TW **00685L：今天收盤觸發（{tw_trigger_txt()}） → 下一個台股交易日減到 {pct(a685['target'])}**，之後照模型。")
        else:
            lines.append(f"TW 00685L：✅ 已在 {dstr(tt['date'])} 觸發、隔天調到模型目標，之後照模型。")
        if ah["on"]:
            lines.append(f"🔴 **微台：模型目前要放空 {lots} 口**（你起始 0 口 → 還沒放空的話，下一個台股交易日放空 {lots} 口）；"
                         f"加權站回季線或費半翻多就平倉（通常和 00685L 減碼同一天）。")
        else:
            lines.append("🟢 微台：模型目前不放空（0 口），維持 0 口。")
        if us_st == "waiting":
            lines.append(f"US **SOXL+MUU：先續抱**（模型目標 SOXL {pct(asx['target'])}、MUU {pct(amuu_t)}）。"
                         f"費半收盤站上季線 **{tu['level']:,.0f}**（距今 {tu['level'] / tu['close'] - 1:+.1%}）"
                         f"或翻多（{tu['upper']:,.0f}） → 下一個美股交易日把 SOXL、MUU 調到當時的模型目標"
                         f"（MUU 只在費半與美光都多頭時才留）。")
        elif us_st == "signal":
            lines.append(f"US **SOXL+MUU：今天收盤觸發（{us_trigger_txt()}） → 下一個美股交易日 SOXL 調到 {pct(asx['target'])}、"
                         f"MUU 調到 {pct(amuu_t)}**，之後照模型。")
        else:
            lines.append(f"US SOXL+MUU：✅ 已在 {dstr(tu['date'])} 觸發、隔天調到模型目標，之後照模型。")
        if mup is not None:
            if not mup["active"]:
                lines.append(f"🟡 **MU：{mup['shares']} 股先留著**（轉換期新 vest 也先留著）；費半站上季線那天，"
                             f"若還是賣出狀態（目前{'是' if mup['sell_state'] else '不是'}）就全部賣出，錢轉入美股交易資金。")
        st.info("📋 **轉換計畫**（從 " + dstr(trans["start"]) + " 的實際持股開始：00685L 100%、SOXL+MUU 100%、"
                f"MU {int(getattr(PLAN, 'MU_SHARES', 0))} 股、微台 {int(getattr(PLAN, 'START_HEDGE_LOTS', 0))} 口）\n\n"
                + "\n".join(f"- {x}" for x in lines))
        st.caption("為什麼不立刻照模型減碼？回測 1996–2026 年「空頭已走 3–12 週、手上還是滿倉」的情況："
                   "等指數站回季線再減，平均報酬比立刻減高，最慘的情況又比一直抱著少賠很多（詳見 BACKTEST.md「v3.4 轉換計畫」）。"
                   "這是一次性的計畫：兩邊都觸發後這一段會自動消失，之後全部照模型。")
    elif trans is not None:
        st.caption(f"📋 轉換計畫已完成（台股 {dstr(trans['tw']['date'])}、美股 {dstr(trans['us']['date'])} 觸發），目前全部照模型。")

    notes = []
    for df_, which, nm, hi, lo in ((twf, "00685l", "加權", p.trim_hi_tw, p.trim_lo_tw), (usf, "soxl", "費半", p.trim_hi_sox, p.trim_lo_sox)):
        last = df_.iloc[-1]
        if int(last["state"]) == 1 and bool(last["hot"]):
            notes.append(f"🔥 **過熱提醒**：{nm}季線乖離 {last['bias']:+.1%}（超過 {hi:.0%} 算過熱，回到 {lo:.0%} 以下才解除）。回測顯示乖離過大就減碼平均少賺，所以只提醒、不動作"
                         + ("；SOXL 另有 RSI 背離調節會自動處理。" if which == "soxl" else "。"))
    for x in notes:
        st.warning(x)
    st.caption(f"🕒 報價更新：台北時間 {fetched_at:%m/%d %H:%M}（每 5 分鐘自動更新）｜美股收盤後（台北時間約 "
               f"{S.us_close_in_taipei()}）才產生正式訊號；台股某天的訊號也要等同一天美股收盤後才確定。"
               "00685L、微台在下一個台股交易日盤中執行；SOXL、MUU、MU 在下一個美股交易日（台北時間晚上）執行。")

    st.markdown("### 📊 建議配置")
    c1, c2, c3, c4, c5 = st.columns(5)
    if tw_st == "waiting":
        c1.metric("tw 00685L（佔台股資金）", "100%", f"轉換期｜模型 {pct(a685['target'])}", delta_color="off")
    else:
        c1.metric("tw 00685L（佔台股資金）", pct(a685["target"]))
    c2.metric("🔴 微台空單", f"{lots} 口" if ah["on"] else "0 口",
              {"open": "下一個交易日放空", "close": "下一個交易日平倉"}.get(ah["kind"]), delta_color="off")
    if us_st == "waiting":
        c3.metric("us SOXL（佔美股交易資金）", "續抱", f"轉換期｜模型 {pct(asx['target'])}", delta_color="off")
        c4.metric("us MUU（佔美股交易資金）", "續抱", f"轉換期｜模型 {pct(amuu_t)}", delta_color="off")
    else:
        c3.metric("us SOXL（佔美股交易資金）", pct(asx["target"]))
        c4.metric("us MUU（佔美股交易資金）", pct(amuu_t) if amuu is not None else "無資料")
    if mup is not None:
        c5.metric("🟡 MU (RSU/ESPP)", f"{mup['shares']} 股",
                  f"下一個交易日賣 {mup['pending'][1]} 股" if mup["pending"] is not None else
                  ("先留著" if not mup["active"] or not mup["sell_state"] else "賣出狀態"), delta_color="off")
    else:
        c5.metric("🟡 MU (RSU/ESPP)", mua["target"] if mua is not None else "無資料")

    hedge_stage = ("確認空頭型：空單持有中" if ah["on"] else "確認空頭型：等待確認") + \
        f"（費半{'空頭' if ah['state'] == 0 else '多頭'}、加權連 {ah['below_days']} 天收在季線下）"
    tw_row = {"標的": "tw 00685L（台股資金）", "目標": pct(a685["target"]), "目前階段": S.status_text(twf, "00685l", p),
              "建議動作": S.action_text(a685, "00685l", p)}
    if tw_st == "waiting":
        tw_row.update({"目標": "100%（轉換期）", "目前階段": f"模型目標 {pct(a685['target'])}｜" + tw_row["目前階段"],
                       "建議動作": f"續抱 100%；加權收盤站上季線 {trans['tw']['level']:,.0f} 或費半翻多 → 減到模型目標"})
    elif tw_st == "signal" and a685["target"] < 0.995:
        tw_row["建議動作"] = f"減碼至 {pct(a685['target'])}（轉換計畫，下一個台股交易日）"
    rows = [tw_row, {"標的": "台股現金", "目標": "0%" if tw_st == "waiting" else pct(1 - a685["target"]),
                     "目前階段": "-", "建議動作": "-"},
            {"標的": "🔴 微台空單", "目標": f"{lots} 口" if ah["on"] else "0 口", "目前階段": hedge_stage,
             "建議動作": ah["action"]}]
    sx_row = {"標的": "us SOXL（美股交易資金）", "目標": pct(asx["target"]), "目前階段": S.status_text(usf, "soxl", p),
              "建議動作": S.action_text(asx, "soxl", p)}
    if us_st == "waiting":
        sx_row.update({"目標": "續抱（轉換期）", "目前階段": f"模型目標 {pct(asx['target'])}｜" + sx_row["目前階段"],
                       "建議動作": f"SOXL+MUU 續抱；費半收盤站上季線 {trans['us']['level']:,.0f} 或翻多 → 調到模型目標"})
    elif us_st == "signal":
        sx_row["建議動作"] = f"調到 {pct(asx['target'])}（轉換計畫，下一個美股交易日）"
    rows.append(sx_row)
    if amuu is not None:
        m_ = muf.iloc[-1]
        stage = ("費半與美光都是多頭：持有" if int(m_["both"]) == 1 else
                 "、".join(x for x in (("費半空頭" if int(m_["sox_state"]) == 0 else ""),
                                       ("美光空頭" if int(m_["state"]) == 0 else "")) if x) + "：空手")
        mrow = {"標的": "us MUU（美股交易資金）", "目標": pct(amuu["target"]), "目前階段": stage,
                "建議動作": S.action_text(amuu, "muu", p)}
        if us_st == "waiting":
            mrow.update({"目標": "續抱（轉換期）", "目前階段": f"模型目標 {pct(amuu_t)}｜" + stage, "建議動作": "和 SOXL 同一天調整"})
        elif us_st == "signal":
            mrow["建議動作"] = f"調到 {pct(amuu_t)}（轉換計畫，下一個美股交易日）"
        rows.append(mrow)
    rows.append({"標的": "美股交易資金的現金",
                 "目標": "0%（轉換期）" if us_st == "waiting" else pct(1 - asx["target"] - amuu_t),
                 "目前階段": "-", "建議動作": "-"})
    if muf is not None:
        m_ = muf.iloc[-1]
        stage = (f"美光 ${m_['close']:.2f}，{p.mu_ma} 日線 ${m_['ma']:,.0f}（{'多頭' if int(m_['state']) == 1 else '空頭'}）；"
                 f"費半{'多頭' if int(m_['sox_state']) == 1 else '空頭'}")
        if mup is not None:
            if mup["pending"] is not None:
                act = f"下一個美股交易日賣出 {mup['pending'][1]} 股"
            elif not mup["active"]:
                act = "轉換期：先留著（新 vest 也先留著）"
            elif mup["sell_state"]:
                act = "賣出狀態：新 vest 的股票直接賣"
            else:
                act = mua["action"] if mua is not None else "續抱"
            rows.append({"標的": "🟡 MU (RSU/ESPP，只賣不買)", "目標": f"{mup['shares']} 股", "目前階段": stage, "建議動作": act})
        elif mua is not None:
            rows.append({"標的": "🟡 MU (RSU/ESPP，只賣不買)", "目標": mua["target"], "目前階段": stage, "建議動作": mua["action"]})
    elif "mu" in errors:
        rows.append({"標的": "🟡 MU/MUU", "目標": "-", "目前階段": "美光報價抓取失敗，暫時只顯示 SOXL", "建議動作": "-"})
    st.table(pd.DataFrame(rows).set_index("標的"))
    st.caption(f"「台股資金」「美股交易資金」(SOXL+MUU+現金) 是你放在這套策略的錢，程式不需要知道金額；"
               f"MU 是公司發的股票，另外以股數計算，賣掉的錢轉入美股交易資金。"
               f"「照建議操作者目前約 X%」是假設之前都照模型操作、加上漲跌後推算的佔比；"
               f"和目標相差超過 {p.rebalance_gap * 100:.0f} 個百分點才調整（承接、翻多空等訊號日一律照做）。"
               f"微台口數：回測假設空單名目約為台股資金的 50%，每口名目 ≈ 加權 × 10 元"
               + (f"（≈ ${ah['contract_value']:,.0f} 元" if ah.get("contract_value") else "") + "）。")

    if mup is not None:
        with st.expander(f"🟡 MU 股數與 vest 時程（目前應持有 {mup['shares']} 股，之後還會 vest {mup['remaining']} 股）"):
            nv = "、".join(f"{dstr(d)} {n} 股" for d, n in mup["next_vests"]) or "沒有了"
            st.markdown(f"- 接下來的 vest：{nv}\n"
                        f"- vest 當天怎麼做：**轉換期**先留著；之後若 MU 是**賣出狀態**（費半或美光空頭）→ 直接賣；"
                        f"**持有狀態** → 先留著，美光過熱（高於 {p.mu_top_ma} 日線 {p.mu_top:.0%}）賣 1/3、轉空全部賣。\n"
                        f"- 股數是用 my_plan.py 的起始股數與 vest 時程、照規則推算的；實際股數不同時以你的帳戶為準，"
                        f"「賣 1/3」就是手上股數的 1/3（四捨五入、至少 1 股）。")
            if mup["log"]:
                show_df(pd.DataFrame(mup["log"]).iloc[::-1], hide_index=True)

    st.markdown("### 🔋 子彈狀態（模型的現金與下一批承接）")
    st.table(S.ammo_status(res))
    st.caption(("轉換期你實際上沒有現金，這張表是模型的狀態；轉換完成後就會一致。" if (tw_st == "waiting" or us_st == "waiting") else "")
               + "現金＝目標佔比以外的資金，就是低檔承接的子彈。回測顯示子彈主要來自「費半轉空時出清」，"
               "比高檔調節存下的多很多；所以多頭時新收入直接買到目標，空頭時先留現金，等上面的條件再照新目標加碼。")

    if prev is not None:
        pv685, pvsx, pvh = float(prev["tw"]["w_00685l"].iloc[-1]), float(prev["us"]["w_soxl"].iloc[-1]), \
            int(prev["tw"]["hedge_on"].iloc[-1])
        src = []
        if res["tw_live"] is not None:
            src.append(f"加權盤中 {float(res['tw_live'].iloc[-1]):,.0f}")
        elif len(res["tw_pending"]):
            src.append(f"加權今天收盤 {float(res['tw_pending'].iloc[-1]):,.0f}（等美股今晚收盤才確定）")
        if res["sox_live"] is not None:
            src.append(f"費半盤中 {float(res['sox_live'].iloc[-1]):,.0f}")
        diff = abs(pv685 - a685["target"]) > 1e-9 or int(ah["on"]) != int(pvh) or \
            abs(pvsx - asx["target"]) > 0.15 or int(prev["us"]["state"].iloc[-1]) != int(usf["state"].iloc[-1])
        msg = (f"📡 預估（尚未收盤確定，僅供參考；依據：{'、'.join(src)}）：若以目前價格收盤 → "
               f"模型目標 00685L {pct(pv685)}、SOXL {pct(pvsx)}")
        if amuu is not None and prev.get("mu") is not None:
            pvmu = float(prev["mu"]["w_muu"].iloc[-1])
            msg += f"、MUU {pct(pvmu)}"
            diff = diff or abs(pvmu - amuu["target"]) > 1e-9
        msg += f"、微台 {'放空 ' + str(lots) + ' 口' if pvh else '不放空'}"
        if trans is not None:
            ptr = S.transition_plan(prev, PLAN)
            for k, nm in (("tw", "00685L"), ("us", "SOXL+MUU")):
                if trans[k]["status"] == "waiting" and ptr[k]["status"] != "waiting":
                    msg += f"；⚠️ {nm} 轉換條件會成立（收盤後確認）"
                    diff = True
        st.info(msg + ("。⚠️ 與正式建議不同，收盤後請再確認。" if diff else "。與正式建議相同。"))

    st.markdown("### 🧭 每日總結")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### tw 台股：加權指數＋籌碼")
        try:
            chips, chip_err, chip_at = get_chips()
        except Exception as e:  # 籌碼只做參考，失敗不影響訊號
            chips, chip_err, chip_at = {}, {"all": f"籌碼資料：{type(e).__name__}"}, None
        for line in S.summary_tw(res, snap, chips):
            st.markdown(f"- {line}")
        if chip_err:
            st.caption("籌碼資料暫時抓不到：" + "、".join(chip_err.values()) +
                       "（證交所/期交所網站維護、假日或海外連線受限時會發生；不影響進出場訊號）")
        st.caption("籌碼只做參考、不參與訊號：免費資料沒有足夠長的歷史可以回測。資料日以各項括號內日期為準。")
    with c2:
        st.markdown("#### us 美股：費半指數＋情緒")
        for line in S.summary_us(res, snap):
            st.markdown(f"- {line}")
        st.caption("美股沒有像台股一樣公開的每日法人籌碼，這裡用 VIX、VIX 期限結構與 SOXL 成交量代替，只做參考。")

    st.markdown("### 📍 下一步關鍵價位")
    kl = S.key_levels(res)
    extra = []
    if tw_st == "waiting":
        t_ = trans["tw"]
        extra.append({"項目": "📋 轉換：加權季線", "價位": f"{t_['level']:,.0f}", "距今": f"{t_['level'] / t_['close'] - 1:+.1%}",
                      "說明": "加權收盤站上 → 00685L 減到模型目標（微台同時平倉）"})
    if us_st == "waiting":
        u_ = trans["us"]
        extra.append({"項目": "📋 轉換：費半季線", "價位": f"{u_['level']:,.0f}", "距今": f"{u_['level'] / u_['close'] - 1:+.1%}",
                      "說明": "費半收盤站上 → SOXL、MUU 調到模型目標；MU 若仍是賣出狀態就全部賣"})
    if extra:
        kl = pd.concat([pd.DataFrame(extra), kl], ignore_index=True)
    if len(kl):
        st.table(kl.set_index("項目"))

    st.markdown("### 📜 最近訊號紀錄（模型，新→舊）")
    if len(events):
        st.table(events.set_index("訊號日"))
    else:
        st.write("這段資料期間沒有需要動作的訊號。")
    st.caption("訊號日＝收盤日，於下一個交易日執行。幾天沒打開時，照這裡最新一筆之後的配置調整即可。"
               "訊號紀錄是用同一套規則從歷史價格推算的模型紀錄，不是你的實際交易紀錄。")
    st.caption("※ 本頁為規則化模型的輸出，不是投資建議。槓桿 ETF 與期貨波動極大，請自行控制投入金額。")

# --------------------------------------------------------------------------- 分頁 2：趨勢圖
with tab2:
    yrs = st.slider("顯示最近幾年", 1, 10, 2)
    t0 = usf.index[-1] - pd.DateOffset(years=yrs)
    d = usf.loc[usf.index >= t0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], name="費半", line=dict(color="#1f77b4", width=1.6)))
    fig.add_trace(go.Scatter(x=d.index, y=d["ma"], name="200日線", line=dict(color="#ff7f0e", width=1.4)))
    fig.add_trace(go.Scatter(x=d.index, y=d["upper"], name="轉多線 +4%", line=dict(color="#2ca02c", dash="dot", width=1)))
    fig.add_trace(go.Scatter(x=d.index, y=d["lower"], name="轉空線 -4%", line=dict(color="#d62728", dash="dot", width=1)))
    if p.left_enabled:
        for j, lv in enumerate(p.left_levels_sox, start=1):
            fig.add_trace(go.Scatter(x=d.index, y=d["hi"] * (1 - lv), name=f"承接第{j}批（距離點 -{lv:.0%}）",
                                     line=dict(color="#9467bd", dash="dash", width=0.8)))
    on = d["state"].to_numpy()
    i = 0
    while i < len(on):
        if on[i] == 1:
            j = i
            while j + 1 < len(on) and on[j + 1] == 1:
                j += 1
            fig.add_vrect(x0=d.index[i], x1=d.index[j], fillcolor="green", opacity=0.08, line_width=0)
            i = j + 1
        else:
            i += 1
    fz = (d["flat_m"] < 1 - 1e-9).to_numpy() if p.flat_enabled else np.zeros(len(d), dtype=bool)
    i = 0
    while i < len(fz):                                      # 灰底＝盤整調節期間 (v3.2)
        if fz[i]:
            j = i
            while j + 1 < len(fz) and fz[j + 1]:
                j += 1
            fig.add_vrect(x0=d.index[i], x1=d.index[j], fillcolor="gray", opacity=0.18, line_width=0)
            i = j + 1
        else:
            i += 1
    add_marks(fig, d, d["close"], [("top", "RSI 背離調節", "triangle-down", "#ff7f0e"),
                                   ("buyback", "回落買回", "triangle-up", "#2ca02c"),
                                   ("flat", "盤整調節", "square", "#7f7f7f"),
                                   ("maup", "均線上揚買回", "diamond", "#2ca02c"),
                                   ("left", "跌幅分批承接", "triangle-up", "#9467bd")])
    fig.update_layout(height=420, margin=dict(t=30, b=10, l=10, r=10), legend=dict(orientation="h"),
                      title="費半指數與多空開關（綠底＝多頭、灰底＝盤整調節）；紫色虛線＝空頭時的承接價位；"
                            "▼調節 ▲買回/承接 ■盤整調節 ◆均線上揚買回")
    show_chart(fig)

    if muf is not None:                                     # v3.3 美光
        mq = muf.loc[muf.index >= t0]
        fm = go.Figure()
        fm.add_trace(go.Scatter(x=mq.index, y=mq["close"], name="美光 MU", line=dict(color="#1f77b4", width=1.6)))
        fm.add_trace(go.Scatter(x=mq.index, y=mq["ma"], name=f"{p.mu_ma}日線", line=dict(color="#ff7f0e", width=1.4)))
        fm.add_trace(go.Scatter(x=mq.index, y=mq["upper"], name=f"轉多線 +{p.mu_band:.0%}", line=dict(color="#2ca02c", dash="dot", width=1)))
        fm.add_trace(go.Scatter(x=mq.index, y=mq["lower"], name=f"轉空線 -{p.mu_band:.0%}", line=dict(color="#d62728", dash="dot", width=1)))
        if p.mu_sell == "trend":
            fm.add_trace(go.Scatter(x=mq.index, y=mq["ma_top"] * (1 + p.mu_top), name=f"過熱線 ({p.mu_top_ma}日線 +{p.mu_top:.0%})",
                                    line=dict(color="#9467bd", dash="dash", width=0.8)))
        bz = mq["both"].to_numpy()
        i = 0
        while i < len(bz):
            if bz[i] == 1:
                j = i
                while j + 1 < len(bz) and bz[j + 1] == 1:
                    j += 1
                fm.add_vrect(x0=mq.index[i], x1=mq.index[j], fillcolor="green", opacity=0.08, line_width=0)
                i = j + 1
            else:
                i += 1
        add_marks(fm, mq, mq["close"], [("mutop", "MU 過熱賣 1/3", "triangle-down", "#9467bd"),
                                        ("musell", "MU 全部賣出", "x", "#d62728"),
                                        ("muuon", "MUU 買進", "triangle-up", "#2ca02c")])
        fm.update_layout(height=380, margin=dict(t=30, b=10, l=10, r=10), legend=dict(orientation="h"),
                         title="美光 MU（綠底＝費半與美光都多頭：持有 MUU、MU 可續抱）；▼過熱賣 1/3 ✕轉空全部賣 ▲MUU 買進")
        show_chart(fm)

    t = twf.loc[twf.index >= t0]
    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=t.index, y=t["close"], name="加權", line=dict(color="#1f77b4", width=1.6)))
    f2.add_trace(go.Scatter(x=t.index, y=t["ma_h"], name="季線（避險用）", line=dict(color="#ff7f0e", width=1.2)))
    f2.add_trace(go.Scatter(x=t.index, y=res["twii"].rolling(200).mean().reindex(t.index), name="200日線",
                            line=dict(color="#7f7f7f", width=1)))
    if p.left_enabled:
        for j, lv in enumerate(p.left_levels_tw, start=1):
            f2.add_trace(go.Scatter(x=t.index, y=t["hi"] * (1 - lv), name=f"承接第{j}批（距離點 -{lv:.0%}）",
                                    line=dict(color="#9467bd", dash="dash", width=0.8)))
    if p.sig_enabled:
        f2.add_trace(go.Scatter(x=t.index, y=t["hi"] * (1 - p.sig_dd), name=f"訊號摸底線 (距離點 -{p.sig_dd:.0%}，另需 RSI ≤ {p.sig_rsi:.0f})",
                                line=dict(color="#17becf", dash="dot", width=0.8)))
    add_marks(f2, t, t["close"], [("sig", "訊號摸底", "triangle-up", "#17becf"), ("wb", "W 底右側", "star", "#2ca02c"),
                                  ("left", "跌幅分批承接", "triangle-up", "#9467bd"), ("top", "高檔調節", "triangle-down", "#ff7f0e")])
    hz = t["confirm" if p.hedge_mode != "crash" else "crash"].to_numpy()
    i = 0
    while i < len(hz):
        if hz[i] == 1:
            j = i
            while j + 1 < len(hz) and hz[j + 1] == 1:
                j += 1
            f2.add_vrect(x0=t.index[i], x1=t.index[j], fillcolor="red", opacity=0.08, line_width=0)
            i = j + 1
        else:
            i += 1
    f2.update_layout(height=380, margin=dict(t=30, b=10, l=10, r=10), legend=dict(orientation="h"),
                     title="加權指數（紅底＝微台避險條件成立期間）；▲摸底/承接 ★W 底 ▼調節")
    show_chart(f2)

    fa = go.Figure()
    fa.add_trace(go.Scatter(x=t.index, y=t["w_00685l"] * 100, name="00685L 目標%", line=dict(shape="hv", width=1.6)))
    fa.add_trace(go.Scatter(x=d.index, y=d["w_soxl"] * 100, name="SOXL 目標%", line=dict(shape="hv", width=1.2)))
    if muf is not None and p.muu_share > 0:
        mq2 = muf.loc[muf.index >= t0]
        fa.add_trace(go.Scatter(x=mq2.index, y=mq2["w_muu"] * 100, name="MUU 目標%", line=dict(shape="hv", width=1.2)))
    fa.update_layout(height=280, margin=dict(t=30, b=10, l=10, r=10), legend=dict(orientation="h"),
                     title="規則建議的目標佔比（%）")
    show_chart(fa)

    fv = go.Figure()
    fv.add_trace(go.Scatter(x=d.index, y=d["vol"] * 100, name="費半20日年化波動(%)", line=dict(color="#9467bd", width=1.4)))
    fv.add_trace(go.Scatter(x=[d.index[0], d.index[-1]], y=[p.soxl_vol_target * 100] * 2,
                            name=f"SOXL 滿倉線 ({p.soxl_vol_target:.0%})", line=dict(color="#2ca02c", dash="dot", width=1)))
    fv.add_trace(go.Scatter(x=d.index, y=d["vix"], name="VIX", line=dict(color="#d62728", width=1)))
    fv.add_trace(go.Scatter(x=[d.index[0], d.index[-1]], y=[p.left_vix] * 2, name=f"黑天鵝線 VIX {p.left_vix:.0f}",
                            line=dict(color="#d62728", dash="dot", width=1)))
    fv.update_layout(height=280, margin=dict(t=30, b=10, l=10, r=10), legend=dict(orientation="h"),
                     title="費半波動（高於綠線時 SOXL 佔比 < 100%）與 VIX")
    show_chart(fv)


# --------------------------------------------------------------------------- 分頁 3：回測驗證（與今日建議同一套規則）
@st.cache_data(ttl=6 * 3600, show_spinner="回測計算中…")
def run_suite(data_key):
    suite = S.backtest_suite(res, data, p)
    ep = S.hedge_episodes(suite["tw3"]["confirm"], suite["tw"], p, start=suite["first_valid"])
    yrs = len(suite["tw"].loc[suite["first_valid"]:]) / 252
    mu_ws = S.mu_window_stats(suite["mu"], p, first_valid=suite["first_valid"]) if suite.get("mu") else None
    return {"00685l": suite["00685l"], "soxl": suite["soxl"], "mu": suite.get("mu"), "mu_ws": mu_ws,
            "first_valid": suite["first_valid"], "episode": ep, "years": yrs, "tw": suite["tw"], "sox": suite["sox"]}


def fmt_stat(name, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if name in ("年化報酬", "最大回撤", "持有比例", "交易勝率", "月勝率", "避險勝率", "避險損益合計", "避險天數比例"):
        return f"{v * 100:.1f}%"
    if name in ("完整交易次數", "避險次數"):
        return f"{int(v)}"
    return f"{v:.2f}"


def window_table(strats, first_valid):
    return fmt_windows({name: S.window_stats(bt, first_valid=first_valid) for name, bt in strats.items()})


def fmt_windows(ws_by_name):
    out = {}
    for name, ws in ws_by_name.items():
        row = {}
        for y, v in ws.items():
            if not v:
                row[f"近{y}年"] = "資料不足"
                continue
            wr = f"{v['交易勝率'] * 100:.0f}% ({v['完整交易次數']}筆)" if v["完整交易次數"] else "-"
            row[f"近{y}年"] = f"{v['年化報酬'] * 100:.1f}% / {v['最大回撤'] * 100:.1f}% / {wr}"
        out[name] = row
    return pd.DataFrame(out).T


with tab3:
    st.markdown("回測使用**與今日建議完全相同的函式與固定規則**。ETF 上市後用真實價格（已還原），上市前用槓桿公式模擬；"
                "訊號收盤後產生、**下一個交易日收盤成交**，並扣交易成本。微台以加權指數模擬期貨，空單名目假設為台股資金的 50%，"
                f"另扣殖利率貼水（年 {p.div_tw:.1%}）、轉倉與交易成本。")
    key = (str(data["sox"].index[-1]), len(data["sox"]), str(data["twii"].index[-1]), len(data["twii"]),
           str(res["cut"]), len(data["mu"]) if "mu" in data else 0, len(data["muu"]) if "muu" in data else 0, S.VERSION)
    try:
        suite = run_suite(key)
    except Exception as e:
        st.error(f"回測失敗：{e}")
        suite = None
    if suite:
        fv = suite["first_valid"]
        st.markdown("### 📊 各期間績效（年化報酬 / 最大回撤 / 交易勝率）")
        st.caption("期間都算到最新收盤日。交易勝率＝每筆「從開始有部位到完全出清」的報酬 > 0 的比例；買進持有沒有出場，所以是「-」。"
                   "「v3.3 原設定」＝你之前用的設定（SOXL 波動目標 20%、翻多一次補滿），方便看 v3.4 改了多少。"
                   "資料從 2004 年開始，最長可算 20 年；30 年的近似壓力測試與所有組合的比較見 BACKTEST.md。")
        for k, title in (("00685l", "tw 00685L（台股資金）"), ("soxl", "us 美股交易資金 (SOXL+MUU)"),
                         ("mu", "🟡 MU (RSU/ESPP) 賣出規則：假設一開始 MU 與美股交易資金各半，賣的錢照 SOXL/MUU 規則")):
            if not suite.get(k):
                continue
            st.markdown(f"**{title}**")
            show_df(fmt_windows(suite["mu_ws"]) if k == "mu" else window_table(suite[k], fv))
        if suite.get("mu"):
            st.caption("「MU 那一張表的報酬是「MU＋美股交易資金」整體；三列只差在 MU 怎麼賣；每個期間都從「那一天 MU 與交易資金各半」重新開始算。"
                       "「MUU 上市 (2024-10) 前用 2 倍美光、每年扣短期利率＋12% 模擬（2026 年實際 MUU 大約就是這樣）。")
        st.markdown("### 🔴 微台避險規則本身的表現（確認空頭型，每口）")
        ep = suite["episode"]
        stt = S.episode_stats(ep, suite["years"])
        if stt:
            show_df(pd.DataFrame([{"次數": stt["次數"], "每年": f"{stt['每年次數']:.1f}", "勝率": pct(stt["勝率"], 1),
                                   "平均賺": pct(stt["平均賺"], 1), "平均賠": pct(stt["平均賠"], 1),
                                   "獲利因子": f"{stt['獲利因子']:.2f}" if pd.notna(stt["獲利因子"]) else "-",
                                   "合計（佔每口名目）": pct(stt["合計"], 1), "最多連虧": stt["最多連虧"]}]), hide_index=True)
        st.caption("放空訊號出現後**隔天收盤進場**、解除訊號後**隔天收盤平倉**；損益＝1 - 出場價/進場價（佔進場時每口名目），"
                   "已扣進出成本、每月轉倉與除息貼水。還沒平倉的那一筆算到最新收盤，不列入統計。"
                   "「避險本來就是「小賠很多次、大賺少數幾次」，看獲利因子與大空頭有沒有擋到，比看勝率更重要。」")
        with st.expander("每一筆微台避險"):
            if ep.empty:
                st.write("沒有觸發。")
            else:
                def _out(sig_out, done):
                    if pd.notna(done):
                        return done.date()
                    return "持有中" if pd.isna(sig_out) else "下個交易日收盤平倉"
                e2 = pd.DataFrame({
                    "放空訊號日": ep["訊號日"].dt.date,
                    "進場（隔天收盤）": ep["進場日"].dt.date,
                    "平倉訊號日": ep["出場訊號日"].apply(lambda x: "-" if pd.isna(x) else x.date()),
                    "出場（隔天收盤）": [_out(a, b) for a, b in zip(ep["出場訊號日"], ep["出場日"])],
                    "進場加權": ep["進場加權"].map(lambda x: f"{x:,.0f}"),
                    "出場加權": ep["出場加權"].map(lambda x: f"{x:,.0f}"),
                    "交易日數": ep["交易日數"],
                    "加權漲跌": ep["加權漲跌"].map(lambda x: f"{x * 100:+.1f}%"),
                    "損益": ep["損益"].map(lambda x: f"{x * 100:+.2f}%"),
                    "每口損益(元)": ep["每口損益(元)"].map(lambda x: f"{x:+,.0f}"),
                })
                show_df(e2.iloc[::-1], hide_index=True)
                st.caption("持有中那一筆的「出場加權」是最新收盤價。")

        with st.expander("🔍 指定起始日的詳細回測（權益曲線、空頭期間、每筆交易、逐年報酬）"):
            lo_d, hi_d = fv + pd.Timedelta(days=30), usf.index[-1] - pd.Timedelta(days=400)
            if hi_d <= lo_d:
                st.info("資料期間太短，無法做指定起始日的詳細回測。")
                start = None
            else:
                start = st.date_input("回測起始日", value=min(max(pd.Timestamp("2010-03-11"), lo_d), hi_d),
                                      min_value=lo_d, max_value=hi_d)
            rows_s = ["年化報酬", "最大回撤", "報酬/回撤", "夏普值", "持有比例", "完整交易次數", "交易勝率", "獲利因子", "月勝率", "總倍數"]
            hrows_s = ["避險次數", "避險勝率", "避險損益合計", "避險天數比例"]
            titles = {"00685l": "TW 00685L（台股資金）", "soxl": "US 美股交易資金 (SOXL+MUU)", "mu": "🟡 MU+美股交易資金"}
            for k in ((("00685l", "soxl") + (("mu",) if suite.get("mu") else ())) if start is not None else ()):
                if k == "mu":
                    strats = S.mu_rule_backtests(suite["mu"], p, start=pd.Timestamp(start))
                else:
                    strats = {n: bt.loc[pd.Timestamp(start):].copy() for n, bt in suite[k].items()}
                for bt in strats.values():
                    bt["equity"] = (1 + bt["ret"]).cumprod()
                stats = {n: S.perf_stats(bt) for n, bt in strats.items()}
                st.markdown(f"#### {titles[k]}")
                use_rows = rows_s + (hrows_s if any("避險次數" in v for v in stats.values()) else [])
                show_df(pd.DataFrame({n: [fmt_stat(x, v.get(x)) for x in use_rows] for n, v in stats.items()}, index=use_rows))
                fig = go.Figure()
                for n, bt in strats.items():
                    fig.add_trace(go.Scatter(x=bt.index, y=bt["equity"], name=n))
                fig.update_layout(height=320, yaxis_type="log", margin=dict(t=30, b=10, l=10, r=10),
                                  legend=dict(orientation="h"), title="權益曲線（對數座標，起始=1）")
                show_chart(fig)
                idx_close = suite["tw"] if k == "00685l" else suite["sox"]
                bears = S.bear_markets(idx_close.loc[pd.Timestamp(start):])
                if bears:
                    rb = []
                    for a, b, ddn in bears:
                        row = {"空頭區間": f"{a.date()} → {b.date()}", "指數跌幅": f"{ddn * 100:.1f}%"}
                        for n, bt in strats.items():
                            row[n] = f"{((1 + bt['ret'].loc[a:b]).iloc[1:].prod() - 1) * 100:.1f}%"
                        rb.append(row)
                    st.markdown("每次空頭（指數跌 ≥20%）期間表現")
                    show_df(pd.DataFrame(rb), hide_index=True)
                for n in [x for x in strats if x.startswith("v3.4") and k != "mu"]:
                    tl = S.trade_list(strats[n])
                    if not tl.empty:
                        tl["進場日"] = tl["進場日"].dt.date
                        tl["出場日"] = tl["出場日"].apply(lambda x: "持有中" if pd.isna(x) else x.date())
                        tl["報酬"] = (tl["報酬"] * 100).round(1).astype(str) + "%"
                        st.markdown(f"每筆交易：{n}")
                        show_df(tl, hide_index=True)
                yr = pd.DataFrame({n: (1 + bt["ret"]).groupby(bt.index.year).prod() - 1 for n, bt in strats.items()})
                st.markdown("逐年報酬")
                show_df((yr * 100).round(1).astype(str) + "%")
        st.caption("回測不保證未來績效。模擬期間的槓桿 ETF 與期貨報酬為估算值；實際成交價、基差、匯率與稅費會有差異。")


# --------------------------------------------------------------------------- 分頁 4：規則說明
with tab4:
    st.markdown(f"""
**v3.4：所有規則都固定，沒有開關。** 下面每一項都是 2004–2026 年回測（美股另做 1996–2026 年 30 年近似）裡，
所有組合比下來報酬最高的設定；比較結果見 BACKTEST.md。

**0. 📋 轉換計畫（一次性，從 2026-12-15 你的實際持股開始）**
- 起始：00685L 100%、SOXL+MUU 100%、MU {int(getattr(PLAN, 'MU_SHARES', 0))} 股、微台 0 口（寫在 my_plan.py）
- 台股：00685L 先續抱，**加權收盤站上季線（60 日線）或費半翻多** → 下一個台股交易日減到當時的模型目標；微台一律照模型（現在就放空）
- 美股：SOXL、MUU、MU 先續抱，**費半收盤站上季線（60 日線）或費半翻多** → 下一個美股交易日 SOXL、MUU 調到模型目標，MU 開始照第 7 項賣
- 為什麼：回測「空頭已走 3–12 週、手上還是滿倉」的情況，立刻減碼常賣在低點；一直抱著遇到 2000、2008 年會大賠。
  等反彈站上季線再減，平均報酬比立刻減高，最慘的情況又比一直抱少賠很多。兩邊都觸發後，之後全部照模型

**1. 多空開關（兩檔共用）**
- 費半指數 (^SOX) 收盤 **> 200 日線 × 1.04** → 轉多；**< 200 日線 × 0.96** → 轉空；中間 → 維持原狀態
- 00685L 也看費半：台股以半導體為主、費半通常領先

**2. 多頭**
- 00685L：翻多一次補滿 100%（佔台股資金）
- SOXL：翻多先買 {p.right_first:.0%}，收盤突破前 {p.right_breakout} 日最高收盤再補滿（右側分批，只用在 SOXL）；
  部位 = 規則部位 × min(100%, {p.soxl_vol_target:.0%} ÷ 費半近 20 日年化波動) × SOXL 額度
  （美光也是多頭時 SOXL 額度 {1 - p.muu_share:.0%}、另外 {p.muu_share:.0%} 給 MUU，其他時候 100%）
- 波動目標 {p.soxl_vol_target:.0%}：15%、20%、25%、30%、40%、50%、75%、不調整都比較過，30% 報酬最高、最大回撤和 20% 差不多

**3. 高檔與盤整（只用在 SOXL）**
- 🟠 RSI 背離調節：費半收盤創 {p.div_high} 日新高、RSI ≥ {p.div_rsi:.0f}，但比前高 RSI 低 {p.div_gap:.0f} 以上 → 規則部位調節 {p.div_cut:.0%}
  （最低 {p.div_floor:.0%}）；費半收盤回落到最後一次調節價 -{p.div_buyback:.0%} 以下 → 全部買回
- 📉 盤整調節：費半多頭滿 {p.flat_grace} 個交易日後，200 日線近 {p.flat_k} 個交易日漲跌在 ±{p.flat_slope:.0%} 以內（走平）→ SOXL 調到 0%；
  200 日線 {p.flat_k} 日漲幅回到 +{p.flat_slope:.0%} 以上（重新上揚）→ 賣回
- 🔥 過熱（加權季線乖離 > {p.trim_hi_tw:.0%}、費半 > {p.trim_hi_sox:.0%}）：只提醒，不動作（自動調節回測較差）
- 00685L 不做高檔調節（回測會少賺）

**4. 空頭（左側摸底、右側承接、黑天鵝）**
- 費半轉空 → 兩檔先出清（這是低檔承接「子彈」的主要來源）
- 📉 跌幅分批：指數從 52 週高點每跌到一個門檻就承接一批（每批 {p.left_size:.0%}）：
  加權 -{p.left_levels_tw[0]:.0%}/-{p.left_levels_tw[1]:.0%}/-{p.left_levels_tw[2]:.0%} → 00685L；
  費半 -{p.left_levels_sox[0]:.0%}/-{p.left_levels_sox[1]:.0%}/-{p.left_levels_sox[2]:.0%} → SOXL（再乘波動調整）
- VIX 收盤 ≥ {p.left_vix:.0f} 視為黑天鵝，至少買第 1 批
- 🌊 訊號摸底 (00685L)：加權距 52 週高點跌 ≥ {p.sig_dd:.0%} 且 RSI ≤ {p.sig_rsi:.0f} → 加碼 {p.sig_size:.0%}；
  每段空頭最多 {p.sig_max} 次，每次要比上一次再低 {p.sig_step:.0%} 以上
- ▲ W 底右側 (00685L)：訊號摸底後，加權回測不破低點、再收盤站上頸線且比低點高 3% 以上 → 再加碼 {p.wb_size:.0%}（每段空頭一次）
- 承接部位一直抱到費半翻多

**5. 🔴 微台避險（確認空頭型）**
- **費半空頭 且 加權連續 {p.confirm_days} 天收在季線下** → 放空 {p.hedge_lots} 口；**加權收盤站回季線 或 費半翻多** → 平倉
- 回測假設空單名目約為台股資金的 50%（25%～100% 比較過，50% 在近 3–15 年都最好；75%–100% 只在包含 2008 的 20 年以上較好）；每口名目 = 加權指數 × 10 元，
  保證金約名目的 8–9%，要另外放在期貨帳戶。口數寫在 my_plan.py（目前 {p.hedge_lots} 口）

**6. 執行**
- 只用「已收盤」價格；美股收盤後（台北時間約 05:00、夏令 04:00）出訊號，**下一個交易日**執行
- 台股某天的訊號要等同一天美股收盤後才確定；在那之前畫面會顯示「預估」
- 實際佔比與目標相差超過 {p.rebalance_gap:.0%} 才調整；翻多空、承接、補滿、調節這些訊號日一律照做

**7. us MU/MUU**
- 美光多空：美光收盤 **> {p.mu_ma} 日線 × {1 + p.mu_band:.2f}** → 轉多；**< {p.mu_ma} 日線 × {1 - p.mu_band:.2f}** → 轉空
- **MUU（可買可賣）**：費半多頭 **且** 美光多頭 → MUU {p.muu_share:.0%}（佔美股交易資金），SOXL 用剩下 {1 - p.muu_share:.0%} 的額度；
  任一轉空 → MUU 出清、SOXL 額度回到 100%（空頭時的低檔承接只買 SOXL）
- **MU（公司 RSU/ESPP，只賣不買）**：費半與美光都多頭時持有（新 vest 先留著）；美光收盤高於 {p.mu_top_ma} 日線 {p.mu_top:.0%} 以上（過熱）
  → 賣出手上 MU 的 1/3（至少隔 {p.mu_top_cooldown} 個交易日）；費半或美光任一轉空 → 全部賣出。轉空期間新 vest 的股票直接賣。
  賣的錢轉入美股交易資金，照 SOXL/MUU 目標買
- 含 vest 的回測：這個賣法在 3、10、15、20 年比「vest 就賣」好 5–30 年差不到 0.1 個百分點；長抱不賣最差。
  MUU 的實際成本很高（比 2 倍美光每年少約 12%），而且讓整體更集中在美光一家公司，請自行控制金額

**8. 你原本提到的工具，用在哪裡？**
- 葛蘭碧法則/均線 → 費半 200 日線多空、季線乖離過熱、加權季線避險、轉換計畫的季線
- RSI → SOXL 高檔背離調節、00685L 低檔訊號摸底
- 均線斜率（200 日線走平）→ SOXL 盤整調節
- 美光 150 日線多空、60 日線乖離過熱 → MUU 進出、MU 賣出時機
- K 線型態 → W 底（雙底）右側加碼、SOXL 突破 60 日高點補滿
- 黑天鵝 → VIX ≥ 40 先買第 1 批、確認空頭才避險
- 籌碼（法人、融資、期貨未平倉、P/C 比）→ 每日總結顯示，不參與訊號（沒有足夠長的免費歷史可以回測）

⚠️ 本程式是規則化的監測工具，不是投資建議。槓桿 ETF 與期貨適合短中期波段，長期持有會有波動耗損。
""")
