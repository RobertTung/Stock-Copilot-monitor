# -*- coding: utf-8 -*-
"""
台美槓桿 ETF 趨勢監測系統 v3.2（Streamlit 畫面）
執行：streamlit run app.py 手機與電腦用瀏覽器開同一個網址即可；不需要推播，打開就看得到最新建議。
本程式不需要、也不會儲存你的持股或資產；ETF 建議以「目標佔比 %」表示，微台避險以你設定的口數表示。
側邊欄的設定會記在網址上（例如 ?risk=25&left=1&sig=1&wb=1&div=1&flat=1&flatkeep=0&top=0&hedge=confirm&lots=1），把網址加入書籤或手機主畫面，下次打開就是同樣設定。
"""

import inspect
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import chips as C
import strategy as S

st.set_page_config(page_title="台美槓桿ETF監測 v3.2", page_icon="📊", layout="wide")


# 小工具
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
    """在圖上標出事件（v3.1 調節／買回／摸底／W 底）。marks: [(事件代碼開頭, 名稱, 符號, 顏色)]"""
    codes = df["ev"].fillna("").str.split(",")
    for code, name, sym, color in marks:
        m = codes.apply(lambda cs: any(c.startswith(code) for c in cs)).to_numpy(bool)
        if m.any():
            fig.add_trace(go.Scatter(
                x=df.index[m],
                y=y[m],
                name=name,
                mode="markers",
                marker=dict(symbol=sym, size=11, color=color, line=dict(width=1, color="white")),
            ))


def pct(x, d=0):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


# 設定記在網址上（不用存檔，也不含任何持股資料）
QP = getattr(st, "query_params", None)


def qp_get(key):
    try:
        v = QP.get(key) if QP is not None else None
    except Exception:
        return None
    return v[-1] if isinstance(v, list) and v else v


def qp_index(key, values, default):
    try:
        return values.index(int(qp_get(key)))
    except (TypeError, ValueError):
        return default


def qp_bool(key, default):
    v = qp_get(key)
    return (v == "1") if v in ("0", "1") else default


def qp_save(**kw):
    if QP is None:
        return
    try:
        for k, v in kw.items():
            if qp_get(k) != v:
                QP[k] = v
    except Exception:
        pass


# 資料（報價快取 5 分鐘、籌碼 30 分鐘；抓不到時先顯示上一次成功的資料）
@st.cache_data(ttl=300, show_spinner="下載最新報價中...")
def get_data():
    data, errors = S.fetch_all()
    return data, errors, pd.Timestamp.now(tz="Asia/Taipei")


@st.cache_data(ttl=1800, show_spinner="下載台股籌碼資料中...")
def get_chips():
    out, errors = C.fetch_tw_chips()
    return out, errors, pd.Timestamp.now(tz="Asia/Taipei")


@st.cache_resource
def last_good():
    return {}


# 側邊欄（只有規則設定，不需輸入持股或資產）
DEFAULT = S.Params()
toggle = getattr(st, "toggle", None) or st.checkbox
risk_names, risk_vals = list(S.RISK_LEVELS), [round(v * 100) for v in S.RISK_LEVELS.values()]
mode_keys, mode_names = list(S.HEDGE_MODES), list(S.HEDGE_MODES.values())
hq = {"1": "confirm", "0": "off"}.get(qp_get("hedge"), qp_get("hedge"))  # 相容 v2.2 的 hedge=0/1

with st.sidebar:
    st.header("⚙️ 規則設定")
    st.caption("不需要輸入持股或資產：ETF 建議是「目標佔比 %」，微台是你設定的口數。")
    risk = st.selectbox("SOXL 風險等級（波動目標）", risk_names, index=qp_index("risk", risk_vals, 2))
    st.divider()
    st.markdown("**你的交易邏輯**")
    left_on = toggle("📉 低檔分批承接（跌幅 25/35/45%，推薦）", value=qp_bool("left", DEFAULT.left_enabled))
    sig_on = toggle("🎯 訊號摸底 5%×3（加權距高點跌≥15%且 RSI≤35）", value=qp_bool("sig", DEFAULT.sig_enabled))
    wb_on = toggle("📐 W 底右側 +10%（回測不破、站上頸線）", value=qp_bool("wb", DEFAULT.wb_enabled))
    div_on = toggle("🌀 SOXL RSI 背離調節 10%（回落 8% 買回）", value=qp_bool("div", DEFAULT.div_enabled))
    flat_on = toggle("📏 SOXL 盤整調節（200 日線走平 → 調節，重新上揚買回）", value=qp_bool("flat", DEFAULT.flat_enabled))
    keep_opts = {"0%（積極版，預設）": 0.0, "50%（溫和版）": 0.5}
    keep_name = st.selectbox("📏 盤整時 SOXL 保留", list(keep_opts), index=qp_index("flatkeep", [round(v * 100) for v in keep_opts.values()], 0), disabled=not flat_on)
    top_on = toggle("✂️ 00685L 高檔調節 5%（最低 95%，選用）", value=qp_bool("top", DEFAULT.top_enabled))
    right_on = toggle("📈 右側分批進場（翻多先買一半，突破再補滿）", value=qp_bool("right", DEFAULT.right_enabled))
    trim_on = toggle("🔥 高檔自動調節 1/3（關閉時只提醒）", value=qp_bool("trim", DEFAULT.trim_enabled))
    st.caption(
        "📏 是 v3.2 新規則、🎯📐🌀 是 v3.1 新規則（回測有幫助，預設開啟；關掉 📏=v3.1，再關掉 🎯📐🌀=v3）。"
        "✂️、📈、🔥 回測會少賺，預設關閉。詳細比較見「回測驗證」分頁。"
    )
    st.divider()
    mode_name = st.selectbox(
        "🛡️ 微台指避險",
        mode_names,
        index=mode_keys.index(hq) if hq in mode_keys else mode_keys.index(DEFAULT.hedge_mode),
    )
    hedge_mode = mode_keys[mode_names.index(mode_name)]
    lots = st.selectbox("微台空單口數", [1, 2], index=qp_index("lots", [1, 2], 0), disabled=hedge_mode == "off")
    st.caption(
        "確認空頭型：費半空頭且加權連 3 天收在季線下才放空，站回季線或費半翻多就平倉。"
        "需要期貨帳戶與另備保證金。"
    )
    st.divider()
    if st.button("🔄 重新抓取報價"):
        get_data.clear()  # 只清即時資料快取
        get_chips.clear()
        st.rerun()
    st.caption("📌 設定會自動記在網址上。選好後再把網址加入書籤或手機主畫面，下次打開就是同樣的設定。")

b01 = lambda x: "1" if x else "0"
flat_keep = keep_opts[keep_name]
qp_save(
    risk=str(round(S.RISK_LEVELS[risk] * 100)),
    left=b01(left_on),
    sig=b01(sig_on),
    wb=b01(wb_on),
    div=b01(div_on),
    flat=b01(flat_on),
    flatkeep=str(round(flat_keep * 100)),
    top=b01(top_on),
    right=b01(right_on),
    trim=b01(trim_on),
    hedge=hedge_mode,
    lots=str(lots),
)
p = S.Params(
    soxl_vol_target=S.RISK_LEVELS[risk],
    left_enabled=bool(left_on),
    sig_enabled=bool(sig_on),
    wb_enabled=bool(wb_on),
    div_enabled=bool(div_on),
    flat_enabled=bool(flat_on),
    flat_keep=flat_keep,
    top_enabled=bool(top_on),
    right_enabled=bool(right_on),
    trim_enabled=bool(trim_on),
    hedge_mode=hedge_mode,
    hedge_lots=int(lots),
)

st.title("📊 台美槓桿 ETF 趨勢監測 v3.2")
st.caption(
    "費半 200 日線 ±4% 判斷多空；空頭時跌深分批承接＋訊號摸底（RSI）＋ W 底右側，黑天鵝（VIX ≥ 40）先買第 1 批；"
    "SOXL 多頭時 RSI 背離先調節、回落再買回，200 日線走平（盤整）先調節、重新上揚再買回；"
    "確認空頭才用 1–2 口微台避險。收盤後出訊號、下一個交易日執行。"
)

# 取資料（失敗時明確報錯，不顯示假綠燈）
try:
    data, errors, fetched_at = get_data()
    last_good().update(data=data, errors=errors, fetched_at=fetched_at)
except S.DataError as e:
    lg = last_good()
    if not lg:
        st.error(f"❌ 無法取得必要報價，今天的建議無法產生。\n\n{e}\n\n請稍後按側邊欄的「重新抓取報價」。")
        st.stop()
    data, errors, fetched_at = lg["data"], lg["errors"], lg["fetched_at"]
    st.warning(
        f"⚠️ 報價來源暫時連不上（{e}）。下面先顯示台北時間 {fetched_at:%m/%d %H:%M} 取得的資料，"
        "請稍後按側邊欄的「重新抓取報價」。"
    )

if errors:
    st.warning(
        "⚠️ 部分資料抓取失敗（不影響核心訊號，但相關欄位會空白或改用模擬值）：\n\n"
        + "\n".join(f"- {v}" for v in errors.values())
    )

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
twf, usf = res["tw"], res["us"]
tw_date, us_date = twf.index[-1].date(), usf.index[-1].date()
nxt_tw = (pd.Timestamp(tw_date) + pd.offsets.BDay(1)).date()
nxt_us = (pd.Timestamp(us_date) + pd.offsets.BDay(1)).date()
snap = S.market_snapshot(res, data)
events = S.signal_log(res, 15)

tab1, tab2, tab3, tab4 = st.tabs(["📌 今日建議", "📈 趨勢圖", "🧪 回測驗證", "📖 規則說明"])

# 分頁 1：今日建議
with tab1:
    acts = []
    if a685["kind"] in ("entry", "add", "reduce", "exit"):
        why = "；".join(S.describe_events(twf["ev"].iloc[-1], twf.iloc[-1], "00685l", p)) or "漲跌讓佔比偏離超過門檻"
        acts.append(
            f"🇹🇼 **00685L：{S.action_text(a685, '00685l', p, with_when=False)}** － {why}"
            f"｜台股 {tw_date:%m/%d} 收盤訊號 → **{nxt_tw:%m/%d}（下一個台股交易日）執行**"
        )
    if p.hedge_mode != "off" and ah["kind"] in ("open", "close"):
        acts.append(
            f"🛡️ **微台：{ah['action'].replace('（下一個台股交易日）', '')}**"
            f"｜台股 {tw_date:%m/%d} 收盤訊號 → **{nxt_tw:%m/%d}（下一個台股交易日）執行**"
        )
    if asx["kind"] in ("entry", "add", "reduce", "exit"):
        why = "；".join(S.describe_events(usf["ev"].iloc[-1], usf.iloc[-1], "soxl", p)) or f"費半波動 {usf['vol'].iloc[-1]:.0%}，佔比偏離超過門檻"
        acts.append(
            f"🇺🇸 **SOXL：{S.action_text(asx, 'soxl', p, with_when=False)}** － {why}"
            f"｜美股 {us_date:%m/%d} 收盤訊號 → **美股 {nxt_us:%m/%d} 交易時段（台北時間晚上）執行**"
        )
    if acts:
        st.error("⚠️ **需要動作**\n\n" + "\n".join(f"- {x}" for x in acts))
    else:
        last_txt = (
            f"最近一次訊號：{events['訊號日'].iloc[0]} {events['標的'].iloc[0]}，{events['內容'].iloc[0]}。"
            if len(events)
            else ""
        )
        st.success(f"✅ **今天不需要動作**：維持下表配置即可（台股訊號日 {tw_date}、美股訊號日 {us_date}）。{last_txt}")
    notes = []
    for df_, which, nm, hi in ((twf, "00685l", "加權", p.trim_hi_tw), (usf, "soxl", "費半", p.trim_hi_sox)):
        last = df_.iloc[-1]
        if int(last["state"]) == 1 and bool(last["hot"]) and not p.trim_enabled:
            notes.append(
                f"🔥 **過熱提醒**：{nm}季線乖離 {last['bias']:+.1%}（> {hi:.0%}）。"
                "回測顯示乖離過大就減碼平均少賺，"
                f"所以只提醒；" + ("SOXL 另有 RSI 背離調節（側邊欄 🌀）。" if which == "soxl" else "想鎖利可開啟側邊欄「✂️ 00685L 高檔調節 5%」（最低 95%）。")
            )
    for x in notes:
        st.warning(x)
    st.caption(
        f"🕒 報價更新：台北時間 {fetched_at:%m/%d %H:%M}（每 5 分鐘自動更新）｜美股收盤後（台北時間約 "
        f"{S.us_close_in_taipei()}）才產生正式訊號；台股某天的訊號也要等同一天美股收盤後才確定。"
        "00685L、微台在下一個台股交易日盤中執行；SOXL 在下一個美股交易日（台北時間晚上）執行。"
    )

    st.markdown("### 📋 建議配置")
    c1, c2, c3 = st.columns(3)
    c1.metric("🇹🇼 00685L（佔台股資金）", pct(a685["target"]))
    if p.hedge_mode != "off":
        c2.metric(
            "🛡️ 微台空單",
            f"{ah['lots']} 口" if ah["on"] else "0 口",
            {"open": "下一個交易日放空", "close": "下一個交易日平倉"}.get(ah["kind"]),
            delta_color="off",
        )
    else:
        c2.metric("🛡️ 微台空單", "未啟用")
    c3.metric("🇺🇸 SOXL（佔美股資金）", pct(asx["target"]))
    hedge_stage = {"confirm": "確認空頭型", "crash": "崩跌型", "off": "未啟用"}[p.hedge_mode]
    if p.hedge_mode == "confirm":
        hedge_stage += (": 空單持有中" if ah["on"] else ": 等待確認") + \
            f"（費半{'空頭' if ah['state'] == 0 else '多頭'}、加權連 {ah['below_days']} 天收在季線下）"
    rows = [
        {"標的": "🇹🇼 00685L（台股資金）", "目標": pct(a685["target"]), "目前階段": S.status_text(twf, "00685l", p), "建議動作": S.action_text(a685, "00685l", p)},
        {"標的": "　台股現金", "目標": pct(1 - a685["target"]), "目前階段": "—", "建議動作": "—"},
        {"標的": "🛡️ 微台空單（固定口數）", "目標": (f"{ah['lots']} 口" if ah["on"] else "0 口") if p.hedge_mode != "off" else "未啟用", "目前階段": hedge_stage, "建議動作": ah["action"]},
        {"標的": "🇺🇸 SOXL（美股資金）", "目標": pct(asx["target"]), "目前階段": S.status_text(usf, "soxl", p), "建議動作": S.action_text(asx, "soxl", p)},
        {"標的": "　美股現金", "目標": pct(1 - asx["target"]), "目前階段": "—", "建議動作": "—"},
    ]
    st.table(pd.DataFrame(rows).set_index("標的"))
    st.caption(
        f"「台股資金」「美股資金」是你自己決定放在這套策略的錢，程式不需要知道金額。"
        f"「照建議操作者目前約 X%」是假設之前都照建議操作，加上漲跌後推算的佔比；"
        f"和目標相差超過 {p.rebalance_gap * 100:.0f} 個百分點才調整（承接、翻多空等訊號日一律照做）。"
    )

    st.markdown("### 🎯 子彈狀態（現金與下一批承接）")
    st.table(S.ammo_status(res))
    st.caption(
        "現金＝目標佔比以外的資金，就是低檔承接的子彈。回測顯示子彈主要來自「費半轉空時出清」，"
        "比高檔調節存下的多很多；所以多頭時新收入直接買到目標，空頭時先留現金，等上面的條件再照新目標加碼。"
        "SOXL 多頭時的現金多半來自波動調整，波動降下來會自動加碼。"
    )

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
        diff = abs(pv685 - a685["target"]) > 1e-9 or int(pvh) != int(ah["on"]) or \
            abs(pvsx - asx["target"]) > 0.15 or int(prev["us"]["state"].iloc[-1]) != int(usf["state"].iloc[-1])
        msg = (
            f"⏱️ 預估（尚未收盤確定，僅供參考；依據：{'、'.join(src)}）：若以目前價格收盤 → "
            f"00685L {pct(pv685)}、SOXL {pct(pvsx)}"
        )
        if p.hedge_mode != "off":
            msg += f"、微台 {'放空 ' + str(p.hedge_lots) + ' 口' if pvh else '不放空'}"
        st.info(msg + ("。⚠️ 與正式建議不同，收盤後請再確認。" if diff else "。與正式建議相同。"))

    st.markdown("### 🧭 每日總結")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🇹🇼 台股：加權指數＋籌碼")
        try:
            chips, chip_err, chip_at = get_chips()
        except Exception as e:  # 籌碼只做參考，失敗不影響訊號
            chips, chip_err, chip_at = {}, {"all": f"籌碼資料：{type(e).__name__}"}, None
        for line in S.summary_tw(res, snap, chips):
            st.markdown(f"- {line}")
        if chip_err:
            st.caption(
                "籌碼資料暫時抓不到：" + "、".join(chip_err.values()) +
                "（證交所／期交所網站維護、假日或海外連線受限時會發生；不影響進出場訊號）"
            )
        st.caption("籌碼只做參考、不參與訊號：免費資料沒有足夠長的歷史可以回測。資料日以各項括號內日期為準。")
    with c2:
        st.markdown("#### 🇺🇸 美股：費半指數＋情緒")
        for line in S.summary_us(res, snap):
            st.markdown(f"- {line}")
        st.caption("美股沒有像台股一樣公開的每日法人籌碼，這裡用 VIX、VIX 期限結構與 SOXL 成交量代替，只做參考。")

    st.markdown("### 📍 下一步關鍵價位")
    kl = S.key_levels(res)
    if len(kl):
        st.table(kl.set_index("項目"))

    st.markdown("### 📜 最近訊號紀錄（新→舊）")
    if len(events):
        st.table(events.set_index("訊號日"))
    else:
        st.write("這段資料期間沒有需要動作的訊號。")
    st.caption(
        "訊號日＝收盤日，於下一個交易日執行。幾天沒打開時，照這裡最新一筆之後的配置調整即可。"
        "訊號紀錄是用同一套規則從歷史價格推算的，不是你的實際交易紀錄。"
    )
    st.caption("※ 本頁為規則化模型的輸出，不是投資建議。槓桿 ETF 與期貨波動極大，請自行控制投入金額。")

# 分頁 2：趨勢圖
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
            fig.add_trace(go.Scatter(
                x=d.index,
                y=d["hi"] * (1 - lv),
                name=f"承接第{j}批（距高點 -{lv:.0%}）",
                line=dict(color="#9467bd", dash="dash", width=0.8),
            ))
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
    while i < len(fz):  # 灰底＝盤整調節期間（v3.2）
        if fz[i]:
            j = i
            while j + 1 < len(fz) and fz[j + 1]:
                j += 1
            fig.add_vrect(x0=d.index[i], x1=d.index[j], fillcolor="gray", opacity=0.18, line_width=0)
            i = j + 1
        else:
            i += 1
    add_marks(fig, d, d["close"], [
        ("top", "RSI 背離調節", "triangle-down", "#ff7f0e"),
        ("buyback", "回落買回", "triangle-up", "#2ca02c"),
        ("flat", "盤整調節", "square", "#7f7f7f"),
        ("maup", "均線上揚買回", "diamond", "#2ca02c"),
        ("left", "跌幅分批承接", "triangle-up", "#9467bd"),
    ])
    fig.update_layout(
        height=420,
        margin=dict(t=30, b=10, l=10, r=10),
        legend=dict(orientation="h"),
        title="費半指數與多空開關（綠底＝多頭、灰底＝盤整調節）；紫色虛線＝空頭時的承接價位；▼調節 ▲買回／承接 ■盤整調節 ◆均線上揚買回",
    )
    show_chart(fig)

    t = twf.loc[twf.index >= t0]
    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=t.index, y=t["close"], name="加權", line=dict(color="#1f77b4", width=1.6)))
    f2.add_trace(go.Scatter(x=t.index, y=t["ma_h"], name="季線（避險用）", line=dict(color="#ff7f0e", width=1.2)))
    f2.add_trace(go.Scatter(x=t.index, y=res["twii"].rolling(200).mean().reindex(t.index), name="200日線", line=dict(color="#7f7f7f", width=1)))
    if p.left_enabled:
        for j, lv in enumerate(p.left_levels_tw, start=1):
            f2.add_trace(go.Scatter(
                x=t.index,
                y=t["hi"] * (1 - lv),
                name=f"承接第{j}批（距高點 -{lv:.0%}）",
                line=dict(color="#9467bd", dash="dash", width=0.8),
            ))
    if p.sig_enabled:
        f2.add_trace(go.Scatter(
            x=t.index,
            y=t["hi"] * (1 - p.sig_dd),
            name=f"訊號摸底線（距高點 -{p.sig_dd:.0%}，另需 RSI ≤ {p.sig_rsi:.0f}）",
            line=dict(color="#17becf", dash="dot", width=0.8),
        ))
    add_marks(f2, t, t["close"], [
        ("sig", "訊號摸底", "triangle-up", "#17becf"),
        ("wb", "W 底右側", "star", "#2ca02c"),
        ("left", "跌幅分批承接", "triangle-up", "#9467bd"),
        ("top", "高檔調節", "triangle-down", "#ff7f0e"),
    ])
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
    f2.update_layout(
        height=380,
        margin=dict(t=30, b=10, l=10, r=10),
        legend=dict(orientation="h"),
        title="加權指數（紅底＝微台避險條件成立期間）；▲摸底／承接 ★W 底 ▼調節",
    )
    show_chart(f2)

    fa = go.Figure()
    fa.add_trace(go.Scatter(x=t.index, y=t["w_00685l"] * 100, name="00685L 目標%", line=dict(shape="hv", width=1.6)))
    fa.add_trace(go.Scatter(x=d.index, y=d["w_soxl"] * 100, name="SOXL 目標%", line=dict(shape="hv", width=1.2)))
    fa.update_layout(height=280, margin=dict(t=30, b=10, l=10, r=10), legend=dict(orientation="h"), title="規則建議的目標佔比（%）")
    show_chart(fa)

    fv = go.Figure()
    fv.add_trace(go.Scatter(x=d.index, y=d["vol"] * 100, name="費半20日年化波動(%)", line=dict(color="#9467bd", width=1.4)))
    fv.add_trace(go.Scatter(
        x=[d.index[0], d.index[-1]],
        y=[p.soxl_vol_target * 100] * 2,
        name=f"SOXL 滿倉線 {p.soxl_vol_target:.0%}",
        line=dict(color="#2ca02c", dash="dot", width=1),
    ))
    fv.add_trace(go.Scatter(x=d.index, y=d["vix"], name="VIX", line=dict(color="#d62728", width=1)))
    fv.add_trace(go.Scatter(
        x=[d.index[0], d.index[-1]],
        y=[p.left_vix] * 2,
        name=f"黑天鵝線 VIX {p.left_vix:.0f}",
        line=dict(color="#d62728", dash="dot", width=1),
    ))
    fv.update_layout(height=280, margin=dict(t=30, b=10, l=10, r=10), legend=dict(orientation="h"), title="費半波動（高於綠線時 SOXL 佔比 < 100%）與 VIX")
    show_chart(fv)


# 分頁 3：回測驗證（與今日建議同一套規則）
@st.cache_data(ttl=6 * 3600, show_spinner="回測計算中...")
def run_suite(data_key, settings, ratio):
    pp = replace(p, hedge_ratio=ratio)
    suite = S.backtest_suite(res, data, pp)
    ep = {}
    for nm, col in (("確認空頭型", "confirm"), ("崩跌型（v2.2）", "crash")):
        sig = suite["tw3"][col]
        start = suite["first_valid"]
        ep[nm] = S.hedge_episodes(sig, suite["tw"], pp, start=start)
    yrs = len(suite["tw"].loc[suite["first_valid"]:]) / 252
    return {
        "00685l": suite["00685l"],
        "soxl": suite["soxl"],
        "first_valid": suite["first_valid"],
        "episodes": ep,
        "years": yrs,
        "tw": suite["tw"],
        "sox": suite["sox"],
    }


def fmt_stat(name, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if name in ("年化報酬", "最大回撤", "持有比例", "交易勝率", "月勝率", "避險勝率", "避險損益合計", "避險天數比例"):
        return f"{v * 100:.1f}%"
    if name in ("完整交易次數", "避險次數"):
        return f"{int(v)}"
    return f"{v:.2f}"


def window_table(strats, first_valid):
    out = {}
    for name, bt in strats.items():
        ws = S.window_stats(bt, first_valid=first_valid)
        row = {}
        for y, v in ws.items():
            if not v:
                row[f"近{y}年"] = "資料不足"
                continue
            wr = f"{v['交易勝率'] * 100:.0f}%（{v['完整交易次數']}筆）" if v["完整交易次數"] else "—"
            row[f"近{y}年"] = f"{v['年化報酬'] * 100:.1f}% ／ {v['最大回撤'] * 100:.1f}% ／ {wr}"
        out[name] = row
    return pd.DataFrame(out).T


with tab3:
    st.markdown(
        "回測使用**與今日建議完全相同的函式**。ETF 上市後用真實價格（已還原），上市前用槓桿公式模擬；"
        "訊號收盤後產生、**下一個交易日收盤成交**，並扣交易成本。微台以加權指數模擬期貨，"
        f"另扣殖利率貼水（年 {DEFAULT.div_tw:.1%}）、轉倉與交易成本。"
    )
    ratio_opts = {"25%": 0.25, "50%（預設）": 0.5, "100%": 1.0}
    ratio_name = st.selectbox("回測假設：微台空單名目 ÷ 台股資金（你的 1–2 口大約佔台股資金幾 %）", list(ratio_opts), index=1)
    if ah.get("contract_value"):
        st.caption(
            f"換算：每口微台名目 ≈ 加權 × 10 元 ≈ {ah['contract_value']:,.0f} 元。例如台股資金 200 萬、放空 1 口 ≈ "
            f"{ah['contract_value'] / 2_000_000:.0%}；2 口 ≈ {ah['contract_value'] * 2 / 2_000_000:.0%}。"
        )
    key = (str(data["sox"].index[-1]), len(data["sox"]), str(data["twii"].index[-1]), len(data["twii"]), str(res["cut"]))
    settings = (
        p.soxl_vol_target, p.left_enabled, p.right_enabled, p.trim_enabled,
        p.hedge_mode, p.sig_enabled, p.wb_enabled, p.div_enabled,
        p.top_enabled, p.flat_enabled, p.flat_keep,
    )
    try:
        suite = run_suite(key, settings, ratio_opts[ratio_name])
    except Exception as e:
        st.error(f"回測失敗：{e}")
        suite = None
    if suite:
        fv = suite["first_valid"]
        st.markdown("### 📅 各期間績效（年化報酬 ／ 最大回撤 ／ 交易勝率）")
        st.caption(
            "期間都算到最新收盤日。交易勝率＝每筆「從開始有部位到完全出清」的報酬 > 0 的比例；買進持有沒有出場，所以是「—」。"
            "「v3.1」＝同樣的設定、但關掉 v3.2 的 📏 盤整調節（只影響 SOXL；00685L 的規則 v3.2 與 v3.1 相同）；"
            "「v3 舊版規則」＝再關掉 v3.1 新規則（🎯📐🌀✂️），方便比較新舊版。"
            "資料從 2004 年開始，最長可算 20 年；30 年的近似壓力測試見 BACKTEST.md。"
        )
        for k, title in (("00685l", "🇹🇼 00685L（台股資金）"), ("soxl", "🇺🇸 SOXL（美股資金）")):
            st.markdown(f"**{title}**")
            show_df(window_table(suite[k], fv))
        st.markdown("### 🛡️ 微台避險規則本身的表現（每口）")
        hrows, eps = [], suite["episodes"]
        for nm, ep in eps.items():
            stt = S.episode_stats(ep, suite["years"])
            if not stt:
                continue
            hrows.append({
                "規則": nm,
                "次數": stt["次數"],
                "每年": f"{stt['每年次數']:.1f}",
                "勝率": pct(stt["勝率"], 1),
                "平均賺": pct(stt["平均賺"], 1),
                "平均賠": pct(stt["平均賠"], 1),
                "獲利因子": f"{stt['獲利因子']:.2f}" if pd.notna(stt["獲利因子"]) else "—",
                "合計（佔每口名目）": pct(stt["合計"], 1),
                "最多連虧": stt["最多連虧"],
            })
        if hrows:
            show_df(pd.DataFrame(hrows), hide_index=True)
        st.caption(
            "算法與實際操作相同：放空訊號出現後**隔天收盤進場**、解除訊號後**隔天收盤平倉**，口數固定不調整；"
            "損益＝1 − 出場價／進場價（佔進場時每口名目），已扣進出成本、每月轉倉與除息貼水；元／口＝損益 × 進場時每口名目。"
            "還沒平倉的那一筆算到最新收盤，不列入統計。"
            "避險本來就是「小賠很多次、大賺少數幾次」，看獲利因子與大空頭有沒有擋到，比看勝率更重要。"
        )
        for nm, ep in eps.items():
            with st.expander(f"每一筆：{nm}"):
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
                        "平倉訊號日": ep["出場訊號日"].apply(lambda x: "—" if pd.isna(x) else x.date()),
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

        st.markdown("### 🔎 指定起始日的詳細回測")
        lo_d, hi_d = fv + pd.Timedelta(days=30), usf.index[-1] - pd.Timedelta(days=400)
        if hi_d <= lo_d:
            st.info("資料期間太短，無法做指定起始日的詳細回測。")
            start = None
        else:
            start = st.date_input(
                "回測起始日",
                value=min(max(pd.Timestamp("2010-03-11"), lo_d), hi_d),
                min_value=lo_d,
                max_value=hi_d,
            )
            rows_s = ["年化報酬", "最大回撤", "報酬/回撤", "夏普值", "持有比例", "完整交易次數", "交易勝率", "獲利因子", "月勝率", "總倍數"]
            hrows_s = ["避險次數", "避險勝率", "避險損益合計", "避險天數比例"]
            titles = {"00685l": "🇹🇼 00685L（台股資金）", "soxl": "🇺🇸 SOXL（美股資金）"}
            for k in (("00685l", "soxl") if start is not None else ()):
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
                fig.update_layout(
                    height=320,
                    yaxis_type="log",
                    margin=dict(t=30, b=10, l=10, r=10),
                    legend=dict(orientation="h"),
                    title="權益曲線（對數座標，起始=1）",
                )
                show_chart(fig)
                idx_close = suite["tw"] if k == "00685l" else suite["sox"]
                bears = S.bear_markets(idx_close.loc[pd.Timestamp(start):])
                if bears:
                    rb = []
                    for a, b, ddn in bears:
                        row = {"空頭區間": f"{a.date()} → {b.date()}", "指數跌幅": f"{ddn * 100:.1f}%"}
                        for n, bt in strats.items():
                            row[n] = f"{((1 + bt['ret'].loc[a:b].iloc[1:]).prod() - 1) * 100:.1f}%"
                        rb.append(row)
                    with st.expander("每次空頭（指數跌 ≥20%）期間表現"):
                        show_df(pd.DataFrame(rb), hide_index=True)
                for n in [x for x in strats if x.startswith("v3")]:
                    with st.expander(f"每筆交易：{n}"):
                        tl = S.trade_list(strats[n])
                        if not tl.empty:
                            tl["進場日"] = tl["進場日"].dt.date
                            tl["出場日"] = tl["出場日"].apply(lambda x: "持有中" if pd.isna(x) else x.date())
                            tl["報酬"] = (tl["報酬"] * 100).round(1).astype(str) + "%"
                            show_df(tl, hide_index=True)
                yr = pd.DataFrame({n: (1 + bt["ret"]).groupby(bt.index.year).prod() - 1 for n, bt in strats.items()})
                with st.expander("逐年報酬"):
                    show_df((yr * 100).round(1).astype(str) + "%")
        st.caption("回測不保證未來績效。模擬期間的槓桿 ETF 與期貨報酬為估算值；實際成交價、基差、匯率與稅費會有差異。")

# 分頁 4：規則說明
with tab4:
    st.markdown(f"""
**1. 多空開關（兩檔共用，葛蘭碧法則的長期均線版）**
- 費半指數（^SOX）收盤 **> 200 日線 × 1.04** → 轉多；**< 200 日線 × 0.96** → 轉空；中間 → 維持原狀態
- 00685L 也看費半：台股以半導體為主、費半通常領先；回測用加權自己的均線判斷，3–15 年年化少 12–34 個百分點

**2. 多頭（右側）**
- 00685L 100%（佔台股資金）；SOXL = min(100%, {p.soxl_vol_target:.0%} ÷ 費半近 20 日年化波動)（佔美股資金）
- 選用「右側分批」：翻多先買 {p.right_first:.0%}，收盤突破前 {p.right_breakout} 日高點再補滿（目前：{'開啟' if p.right_enabled else '關閉'}）

**3. 高檔（摸頭）與盤整**
- 🌀 **SOXL RSI 背離調節**（v3.1，目前：{'開啟' if p.div_enabled else '關閉'}）：費半收盤創 {p.div_high} 日新高、RSI ≥ {p.div_rsi:.0f}，但比前高 RSI（3 天前往回 {p.div_lookback} 天的最高）低 {p.div_gap:.0f} 以上 → 規則部位調節 {p.div_cut:.0%}（最低 {p.div_floor:.0%}）；費半收盤回落到最後一次調節價 −{p.div_buyback:.0%} 以下 → 全部買回；費半轉空時一起出清
- 📏 **SOXL 盤整調節**（v3.2，目前：{'開啟，盤整時保留 ' + format(p.flat_keep, '.0%') if p.flat_enabled else '關閉'}）：費半多頭滿 {p.flat_grace} 個交易日後，200 日線近 {p.flat_k} 個交易日的漲跌在 ±{p.flat_slope:.0%} 以內（均線走平＝盤整）→ SOXL 規則部位調到 {p.flat_keep:.0%}；200 日線 {p.flat_k} 日漲幅回到 +{p.flat_slope:.0%} 以上（重新上揚）→ 買回；盤整期間費半轉空就照原規則出清。只用在 SOXL（三倍槓桿在長時間盤整時耗損最大），00685L 不受影響
- ✂️ **00685L 高檔調節**（選用，目前：{'開啟' if p.top_enabled else '關閉'}）：加權前一天 RSI ≥ {p.top_rsi:.0f} 且創 20 日新高、今天收盤跌 ≥ {p.top_drop:.1%} → 調節 {p.top_cut:.0%}（最低 {p.top_floor:.0%}）；出現低檔訊號或翻空再翻多才補回。回測會少賺，所以預設關閉
- 🔥 過熱提醒：加權季線乖離 > {p.trim_hi_tw:.0%}、費半季線乖離 > {p.trim_hi_sox:.0%} → 提醒；回到 {p.trim_lo_tw:.0%}/{p.trim_lo_sox:.0%} 以下解除。可改成自動調節 1/3（目前：{'開啟' if p.trim_enabled else '關閉'}；回測較差）

**4. 空頭（左側摸底、右側承接、黑天鵝）**
- 費半轉空 → 兩檔先出清（這是低檔承接「子彈」的主要來源）
- 📉 跌幅分批：指數從 52 週高點每跌到一個門檻就承接一批（每批 {p.left_size:.0%}）：加權 −{p.left_levels_tw[0]:.0%}／−{p.left_levels_tw[1]:.0%}／−{p.left_levels_tw[2]:.0%} → 00685L；費半 −{p.left_levels_sox[0]:.0%}／−{p.left_levels_sox[1]:.0%}／−{p.left_levels_sox[2]:.0%} → SOXL（再乘波動調整）
- VIX 收盤 ≥ {p.left_vix:.0f} 視為黑天鵝，至少買第 1 批
- 🎯 **訊號摸底**（v3.1，00685L，目前：{'開啟' if p.sig_enabled else '關閉'}）：加權距 52 週高點跌 ≥ {p.sig_dd:.0%} 且 RSI ≤ {p.sig_rsi:.0f} → 加碼 {p.sig_size:.0%}；每段空頭最多 {p.sig_max} 次，每次要比上一次再低 {p.sig_step:.0%} 以上（同一訊號至少隔 {p.swing_cooldown} 個交易日）
- 📐 **W 底右側**（v3.1，00685L，目前：{'開啟' if p.wb_enabled else '關閉'}）：訊號摸底後，加權回測不破低點、再收盤站上頸線（反彈高點）且比低點高 3% 以上 → 再加碼 {p.wb_size:.0%}（每段空頭一次）
- 承接部位（跌幅分批＋訊號摸底＋W 底，合計最多 100%）一直抱到費半翻多，翻多時一次補滿（跌幅分批目前：{'開啟' if p.left_enabled else '關閉'}）

**5. 🛡️ 微台避險（{S.HEDGE_MODES[p.hedge_mode]}）**
- 確認空頭型：**費半空頭 且 加權連續 {p.confirm_days} 天收在季線下** → 放空 1–2 口；**加權收盤站回季線 或 費半翻多** → 平倉
- 這時 00685L 多半只剩 0–60% 的承接部位，空單主要保護承接部位和你其他的台股持股；台股完全沒有部位時，等於單純放空
- 崩跌型（v2.2 舊版）：持有 00685L 時，費半 20 日波動 > {p.crash_vol:.0%} 且費半 < {p.crash_ma} 日線 → 放空
- 每口名目 ＝ 加權指數 × 10 元；保證金約名目的 8–9%，要另外放在期貨帳戶

**6. 執行**
- 只用「已收盤」價格；美股收盤後（台北時間約 05:00，夏令 04:00）出訊號，**下一個交易日**執行
- 台股某天的訊號要等同一天美股收盤後才確定；在那之前畫面會顯示「預估」
- 實際佔比與目標相差超過 {p.rebalance_gap:.0%} 才調整；翻多空、承接、補滿、調節這些訊號日一律照做

**7. 你原本提到的工具，用在哪裡？**
- 葛蘭碧法則／均線 → 費半 200 日線多空開關、季線乖離過熱、加權季線避險
- RSI → SOXL 高檔背離調節、00685L 低檔訊號摸底（v3.1）
- 均線斜率（200 日線走平）→ SOXL 盤整調節（v3.2）
- K 線型態 → W 底（雙底）右側加碼（v3.1）
- 黑天鵝 → VIX ≥ 40 先買第 1 批、確認空頭才避險
- 籌碼（法人、融資、期貨未平倉、P/C 比）→ 每日總結顯示，不參與訊號（沒有足夠長的免費歷史可以回測）
- 量能、其他 K 線型態 → 未採用：^SOX 沒有成交量，其他型態也沒有回測證據

⚠️ 本程式是規則化的監測工具，不是投資建議。槓桿 ETF 與期貨適合短中期波段，長期持有會有波動耗損。
""")
