"""持股與交易紀錄：讀取 data/transactions.yaml → 計算持股、成本、損益、現金、RSU 自動歸屬、操作建議。

交易紀錄每筆一行：  - 日期, 代號, 動作, 數量, 價格, 手續費, 備註（舊的 CSV 格式也能讀）
  action：
    INIT      期初持股（只加股數與成本，不動用現金）
    BUY       買進（扣該標的資金池現金；現金不足時自動視為外部入金）
    SELL      賣出（所得存入該標的資金池；MU 存入 CASH_MU）
    DEPOSIT   現金存入（symbol 填 CASH_TW / CASH_US，shares 填金額，price 填 1）
    WITHDRAW  現金提出
    VEST      RSU 歸屬 / ESPP 入帳（加股數，price 為成本，可填 0）
    DIV       現金股利（shares 填金額，price 填 1，存入該標的資金池）
    SPLIT     分割／合併（shares 填比例，例如 1 拆 2 填 2；10 合 1 填 0.1）
    SHORT     期貨空單建倉（symbol 填 TMF 微台／MTX 小台，shares 填口數，price 填成交點數，
              fee 填手續費＋期交稅，note 填合約月份如 202701）
    COVER     期貨空單回補（同上；損益＝(建倉均價 − 回補點數) × 口數 × 每點價值，計入 CASH_TW）
  數量欄可寫 50000、50,000、50張（自動 ×1000）、11口、590股。
"""
from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from .config import LEGACY_TRANSACTIONS_FILE, ROOT, TRANSACTIONS_FILE

ACTIONS = ["BUY", "SELL", "INIT", "DEPOSIT", "WITHDRAW", "VEST", "DIV", "SPLIT", "SHORT", "COVER"]
FUT_ACTIONS = ("SHORT", "COVER")
TX_COLS = ["date", "symbol", "action", "shares", "price", "fee", "note"]


def _qty(v) -> float:
    """數量欄：50000、50,000、50張（×1000）、11口、590股 都可以。"""
    s = str(v if v is not None else "").strip().replace(",", "").replace(" ", "").replace("\u3000", "")
    if s in ("", "nan", "None"):
        return 0.0
    mul = 1.0
    if s.endswith("張"):
        s, mul = s[:-1], 1000.0
    elif s.endswith(("股", "口")):
        s = s[:-1]
    try:
        return float(s) * mul
    except ValueError:
        return float("nan")


def _tx_rows(text: str) -> list[list[str]]:
    """交易紀錄文字 → 每筆 7 欄。支援 YAML 清單（- 日期, 代號, …）與舊的 CSV；# 開頭為說明。"""
    import csv

    rows = []
    for raw in text.splitlines():
        line = raw.strip().lstrip("\ufeff")
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            line = line[1:].strip()
        elif line.endswith(":") and "," not in line:  # 例如「trades:」
            continue
        if not line:
            continue
        row = [x.strip().strip('"').strip("'").strip() for x in next(csv.reader([line], skipinitialspace=True))]
        if row and row[0].lower() in ("date", "日期"):
            continue  # 標題列
        if len(row) > 7:  # 備註裡有逗號 → 併回備註
            row = row[:6] + [", ".join(row[6:])]
        if len(row) < 4:
            continue
        rows.append(row + [""] * (7 - len(row)))
    return rows


def _read_any(p) -> str:
    raw = open(p, "rb").read()
    for enc in ("utf-8-sig", "cp950", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_transactions(text_or_path) -> pd.DataFrame:
    if isinstance(text_or_path, str) and "\n" in text_or_path:
        text = text_or_path
    else:
        p = text_or_path or TRANSACTIONS_FILE
        if not os.path.exists(str(p)) and not text_or_path and LEGACY_TRANSACTIONS_FILE.exists():
            p = LEGACY_TRANSACTIONS_FILE
        text = _read_any(p) if os.path.exists(str(p)) else ""
    df = pd.DataFrame(_tx_rows(text), columns=TX_COLS) if text else pd.DataFrame(columns=TX_COLS)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["symbol"] = df["symbol"].fillna("").astype(str).str.strip().str.upper()
    df["action"] = df["action"].fillna("").astype(str).str.strip().str.upper()
    df["shares"] = df["shares"].map(_qty).fillna(0.0)
    for c in ("price", "fee"):
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce").fillna(0.0)
    df["note"] = df["note"].fillna("").astype(str)
    df = df[df["date"].notna() & (df["symbol"] != "") & df["action"].isin(ACTIONS)]
    return df.reset_index(drop=True)


def _fmt_num(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    if v != v:
        return ""
    if float(v).is_integer():
        return str(int(v))
    return f"{v:.6f}".rstrip("0").rstrip(".")


def to_csv_text(df: pd.DataFrame) -> str:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    for c in ("shares", "price", "fee"):
        out[c] = out[c].map(_fmt_num)
    return out[TX_COLS].to_csv(index=False, lineterminator="\n")


def load_vest_schedule(settings: dict) -> pd.DataFrame:
    """RSU 歸屬時程：settings.yaml → rsu.schedule（歸屬日: 股數）；也相容舊的 CSV 檔。"""
    r = settings.get("rsu", {}) or {}
    sym = r.get("symbol", "MU")
    cols = ["vest_date", "symbol", "shares", "note"]
    rows = []
    sch = r.get("schedule")
    if isinstance(sch, dict):
        rows = [{"vest_date": str(d), "symbol": sym, "shares": q, "note": "RSU"} for d, q in sch.items()]
    elif isinstance(sch, list):
        for x in sch:
            if isinstance(x, dict):
                rows += [{"vest_date": str(d), "symbol": sym, "shares": q, "note": "RSU"} for d, q in x.items()]
            else:
                parts = [t.strip() for t in str(x).split(",")]
                if len(parts) >= 2:
                    rows.append({"vest_date": parts[0], "symbol": sym, "shares": parts[1], "note": "RSU"})
    elif r.get("schedule_file") and (ROOT / r["schedule_file"]).exists():
        rows = pd.read_csv(ROOT / r["schedule_file"]).to_dict("records")
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    df["vest_date"] = pd.to_datetime(df["vest_date"], errors="coerce")
    df["symbol"] = df["symbol"].fillna(sym)
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce").fillna(0)
    return df[df["vest_date"].notna()].sort_values("vest_date").reset_index(drop=True)


@dataclass
class Position:
    code: str
    shares: float = 0.0
    cost: float = 0.0          # 剩餘持股的總成本
    realized: float = 0.0
    vested_auto: float = 0.0

    @property
    def avg_cost(self) -> float:
        return self.cost / self.shares if self.shares > 0 else 0.0


@dataclass
class FutPos:
    """期貨空單部位（只做空）。"""
    symbol: str
    contracts: float = 0.0     # 未平倉空單口數
    avg_price: float = 0.0     # 建倉均價（點）
    realized: float = 0.0      # 已實現損益（元，已扣手續費＋稅）
    fees: float = 0.0
    month: str = ""            # 最近一次建倉的合約月份（備註欄）
    trades: int = 0


@dataclass
class Book:
    positions: dict = field(default_factory=dict)
    cash: dict = field(default_factory=dict)
    external_in: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    futures: dict = field(default_factory=dict)
    last_sell: dict = field(default_factory=dict)   # 代號 → 最近一次 SELL 的日期（判斷賣出訊號是否已執行）


def fut_specs(settings: dict) -> dict:
    from .hedge import fut_cfg

    return fut_cfg(settings)["specs"]


def _month_of(note) -> str:
    import re

    m = re.search(r"(20\d{2})[/-]?(0[1-9]|1[0-2])", str(note or ""))
    return f"{m.group(1)}{m.group(2)}" if m else ""


def build_book(tx: pd.DataFrame, settings: dict, asof: date | None = None) -> Book:
    holdings = settings["holdings"]
    book = Book()
    for code in holdings:
        book.positions[code] = Position(code)
    for acct in settings.get("cash_accounts", {}):
        book.cash[acct] = 0.0
        book.external_in[acct] = 0.0
    asof_ts = pd.Timestamp(asof or date.today())

    rows = tx[tx["date"] <= asof_ts].copy()
    # RSU 自動歸屬
    if settings.get("rsu", {}).get("auto_vest", True):
        vs = load_vest_schedule(settings)
        manual = set(zip(rows.loc[rows["action"] == "VEST", "date"], rows.loc[rows["action"] == "VEST", "symbol"]))
        add = []
        for _, v in vs[vs["vest_date"] <= asof_ts].iterrows():
            if (v["vest_date"], v["symbol"]) not in manual:
                add.append({"date": v["vest_date"], "symbol": v["symbol"], "action": "VEST", "shares": v["shares"],
                            "price": 0.0, "fee": 0.0, "note": "RSU 自動歸屬"})
        if add:
            rows = pd.concat([rows, pd.DataFrame(add)], ignore_index=True)
    order = {"INIT": 0, "DEPOSIT": 1, "VEST": 2, "SPLIT": 3, "BUY": 4, "SELL": 5, "DIV": 6, "WITHDRAW": 7,
             "SHORT": 8, "COVER": 8}
    specs = fut_specs(settings)
    fut_acct = (settings.get("futures") or {}).get("cash_account", "CASH_TW")
    rows["_o"] = rows["action"].map(order).fillna(9)
    rows = rows.sort_values(["date", "_o"], kind="stable")

    for _, r in rows.iterrows():
        sym, act, q, p, fee = r["symbol"], r["action"], float(r["shares"]), float(r["price"]), float(r["fee"])
        if act in ("DEPOSIT", "WITHDRAW"):
            acct = sym if sym in book.cash else None
            if acct is None:
                book.notes.append(f"未知的現金帳戶 {sym}（請用 {', '.join(book.cash)}）")
                continue
            amt = q * (p if p else 1.0)
            book.cash[acct] += amt if act == "DEPOSIT" else -amt
            continue
        if act in FUT_ACTIONS or str(sym).upper() in specs:
            sym = str(sym).upper()
            if sym not in specs or act not in FUT_ACTIONS:
                book.notes.append(f"期貨請用 SHORT／COVER，商品代碼 {'/'.join(specs)}（收到 {sym} {act}）")
                continue
            fp = book.futures.setdefault(sym, FutPos(sym))
            mult = float(specs[sym]["mult"])
            if act == "SHORT":
                fp.avg_price = (fp.avg_price * fp.contracts + p * q) / (fp.contracts + q) if fp.contracts + q > 0 else p
                fp.contracts += q
                fp.fees += fee
                fp.realized -= fee
                fp.trades += 1
                fp.month = _month_of(r.get("note")) or fp.month
                if fut_acct in book.cash:
                    book.cash[fut_acct] -= fee
            else:
                if q > fp.contracts + 1e-9:
                    book.notes.append(f"{sym} 回補 {q:g} 口超過持有 {fp.contracts:g} 口，以持有口數計算")
                    q = fp.contracts
                pnl = (fp.avg_price - p) * q * mult - fee
                fp.realized += pnl
                fp.fees += fee
                fp.contracts -= q
                fp.trades += 1
                if fp.contracts <= 1e-9:
                    fp.contracts, fp.avg_price = 0.0, 0.0
                if fut_acct in book.cash:
                    book.cash[fut_acct] += pnl  # 價差損益（已扣手續費＋稅）入帳
            continue
        if sym not in book.positions:
            book.positions[sym] = Position(sym)
            book.notes.append(f"{sym} 不在 settings.yaml 的 holdings 中（仍會計算持股，但不會給操作建議）")
        pos = book.positions[sym]
        acct = holdings.get(sym, {}).get("cash_account")
        if act == "INIT":
            pos.shares += q
            pos.cost += q * p + fee
        elif act == "VEST":
            pos.shares += q
            pos.cost += q * p
            if r.get("note") == "RSU 自動歸屬":
                pos.vested_auto += q
        elif act == "BUY":
            pos.shares += q
            pos.cost += q * p + fee
            if acct:
                book.cash[acct] -= q * p + fee
                if book.cash[acct] < -1e-6:
                    book.external_in[acct] += -book.cash[acct]
                    book.cash[acct] = 0.0
        elif act == "SELL":
            d = pd.Timestamp(r["date"])
            if sym not in book.last_sell or d > book.last_sell[sym]:
                book.last_sell[sym] = d
            q = min(q, pos.shares) if pos.shares > 0 else q
            avg = pos.avg_cost
            pos.realized += q * (p - avg) - fee
            pos.cost -= q * avg
            pos.shares -= q
            if acct:
                book.cash[acct] += q * p - fee
        elif act == "DIV":
            if acct:
                book.cash[acct] += q * (p if p else 1.0)
        elif act == "SPLIT" and q > 0:
            pos.shares *= q
    return book


def futures_valuation(book: Book, settings: dict, mark: float) -> dict:
    """期貨空單未實現損益（以加權指數收盤估算；實際期貨價有正／逆價差，約差 0～1%）。"""
    specs = fut_specs(settings)
    rows, unreal = [], 0.0
    for sym, fp in book.futures.items():
        mult = float(specs.get(sym, {}).get("mult", 10))
        u = (fp.avg_price - mark) * fp.contracts * mult if fp.contracts > 0 and mark == mark else 0.0
        unreal += u
        rows.append({"symbol": sym, "name": specs.get(sym, {}).get("name", sym), "contracts": fp.contracts,
                     "avg_price": fp.avg_price, "mark": mark, "unrealized": u, "realized": fp.realized,
                     "month": fp.month, "notional": fp.contracts * mult * mark if mark == mark else float("nan"),
                     "margin": fp.contracts * float(specs.get(sym, {}).get("margin", 0))})
    return {"rows": rows, "unrealized": unreal,
            "open": {r["symbol"]: {"contracts": r["contracts"], "month": r["month"]} for r in rows if r["contracts"] > 0}}


def last_price(df: pd.DataFrame | None) -> tuple[float, str]:
    if df is None or len(df) == 0:
        return float("nan"), "—"
    return float(df["Close"].iloc[-1]), pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d")


def valuation(book: Book, settings: dict, prices: dict, fx: float) -> pd.DataFrame:
    rows = []
    for code, pos in book.positions.items():
        h = settings["holdings"].get(code, {})
        px, d = prices.get(code, (float("nan"), "—"))
        cur = h.get("currency", "USD")
        value = pos.shares * px if px == px else float("nan")
        upl = value - pos.cost if value == value else float("nan")
        rows.append({
            "code": code, "name": h.get("name", code), "market": h.get("market", ""), "currency": cur,
            "shares": pos.shares, "lots": pos.shares / h.get("lot", 1) if h.get("lot", 1) > 1 else None,
            "avg_cost": pos.avg_cost, "price": px, "price_date": d, "value": value, "cost": pos.cost,
            "upl": upl, "upl_pct": (upl / pos.cost) if pos.cost > 0 else (float("nan") if pos.shares == 0 else None),
            "realized": pos.realized,
            "value_twd": value * (fx if cur == "USD" else 1.0) if value == value else float("nan"),
        })
    return pd.DataFrame(rows)


def above_target_mode(settings: dict) -> str:
    """持股高於模型目標時的建議方式：hold（預設）＝續抱，只在賣出訊號／需要買進時提示；align＝每天提示對齊模型。"""
    v = str((settings.get("action") or {}).get("above_target", "hold") or "hold").strip().lower()
    return "align" if v in ("align", "match", "rebalance") else "hold"


def _pending_sells(book: Book, codes: list[str], ms: dict) -> list[dict]:
    """近幾個交易日的賣出訊號中，你還沒記錄賣出的（訊號日當天或之後有 SELL 紀錄就算已執行）。"""
    last = max((book.last_sell[c] for c in codes if c in book.last_sell), default=None)
    return [e for e in (ms.get("recent_sells") or []) if last is None or last < pd.Timestamp(e["date"])]


def _md(d: str) -> str:
    return str(d)[5:].replace("-", "/")


EXIT_KINDS = ("crash_exit", "bear_exit")


def _sell_split(book: Book, settings: dict, codes: list[str], prices: dict, vals: dict, sleeve: float,
                frac: float) -> dict:
    """賣出資金池的 frac：依各檔目前市值比例分攤，整張／整股，不超過持有量 → {代號: ("SELL", 股數)}。"""
    inv = sum(v for v in vals.values() if v == v and v > 0)
    plan = {}
    for c in codes:
        h = settings["holdings"][c]
        px = prices.get(c, (np.nan,))[0]
        lot = int(h.get("lot", 1))
        sh = book.positions[c].shares
        v = vals[c]
        if not (px == px and px > 0) or inv <= 0 or not (v == v and v > 0) or not h.get("can_sell", True):
            continue
        q = int(round(frac * sleeve * v / inv / px / lot)) * lot
        q = min(q, int(sh // lot) * lot)
        if q > 0:
            plan[c] = ("SELL", q)
    return plan


def _buy_fill(settings: dict, codes: list[str], prices: dict, vals: dict, cash: float, sleeve: float,
              tgt: float, wsum: float) -> tuple[dict, float]:
    """補到目標 tgt（依 sleeve_weight 分配），最多用完資金池現金 → ({代號: ("BUY", 股數)}, 現金縮放比例)。"""
    need = {}
    for c in codes:
        h = settings["holdings"][c]
        px = prices.get(c, (np.nan,))[0]
        v = vals[c] if vals[c] == vals[c] else 0.0
        w = h.get("sleeve_weight", 1.0) / wsum
        need[c] = max(0.0, tgt * sleeve * w - v) if (px == px and px > 0 and h.get("can_buy", True)) else 0.0
    total = sum(need.values())
    scale = min(1.0, max(cash, 0.0) / total) if total > 0 else 0.0
    plan = {}
    for c in codes:
        if need[c] <= 0:
            continue
        px = prices.get(c, (np.nan,))[0]
        lot = int(settings["holdings"][c].get("lot", 1))
        q = int(math.floor(need[c] * scale / px / lot)) * lot
        if q > 0:
            plan[c] = ("BUY", q)
    return plan, scale


def _hold_plan(book: Book, settings: dict, codes: list[str], ms: dict, prices: dict, vals: dict, cash: float,
               sleeve: float, actual: float, tgt: float, wsum: float, min_reb: float) -> tuple[dict, str | None]:
    """hold 模式：回傳 {代號: (動作, 股數)} 與說明文字。"""
    hold = {c: ("HOLD", 0) for c in codes}
    if sleeve <= 0:
        return hold, None
    # 1) 賣出訊號（還沒執行）→ 賣掉「訊號讓目標下降的幅度」，但不賣到低於模型目標；
    #    轉空頭／黑天鵝出場 → 直接賣到模型目標（全數出場，盡早出場）
    pend = _pending_sells(book, codes, ms)
    if pend and actual > tgt + 1e-9:
        if any(e["kind"] in EXIT_KINDS for e in pend):
            frac = actual - tgt
        else:
            b = pend[0]["before"]
            frac = min(max(0.0, (b if b == b else 1.0) - tgt), actual - tgt)
        if frac >= min_reb:
            plan = dict(hold)
            plan.update(_sell_split(book, settings, codes, prices, vals, sleeve, frac))
            labels = "、".join(dict.fromkeys(e["label"] for e in pend))
            return plan, f"{labels}（{_md(pend[0]['date'])} 訊號）→ 賣出資金池 {frac:.0%}"
    # 2) 低於模型目標 → 補到目標（用資金池現金，不夠就少買）
    if tgt - actual >= min_reb:
        plan = dict(hold)
        plan.update(_buy_fill(settings, codes, prices, vals, cash, sleeve, tgt, wsum)[0])
        if all(a == "HOLD" for a, _ in plan.values()):
            return plan, f"低於模型 {tgt - actual:.0%}，但資金池現金不足，無法補足"
        return plan, None
    # 3) 其餘：續抱（高於模型時註明差多少）
    over = actual - tgt
    return hold, (f"續抱（高於模型 {over:.0%}）" if over >= min_reb else None)


def _align_plan(book: Book, settings: dict, codes: list[str], prices: dict, sleeve: float, tgt: float,
                wsum: float, min_reb: float) -> dict:
    """align 模式（舊版行為）：每檔各自對齊模型目標，差距 ≥ min_rebalance_pct 才提示。"""
    plan = {}
    for c in codes:
        h = settings["holdings"][c]
        px = prices.get(c, (np.nan,))[0]
        lot = int(h.get("lot", 1))
        shares = book.positions[c].shares
        w = h.get("sleeve_weight", 1.0) / wsum
        tv = tgt * sleeve * w
        tshares = math.floor(tv / px / lot) * lot if px == px and px > 0 else shares
        delta = tshares - shares
        gap = (delta * px) / sleeve if sleeve > 0 and px == px else 0.0
        if abs(gap) < min_reb or delta == 0:
            plan[c] = ("HOLD", 0)
        elif delta < 0 and h.get("can_sell", True):
            plan[c] = ("SELL", -delta)
        elif delta > 0 and h.get("can_buy", True):
            plan[c] = ("BUY", delta)
        else:
            plan[c] = ("HOLD", 0)
    return plan


def suggestions(book: Book, settings: dict, prices: dict, market_state: dict, extra_cash: dict | None = None) -> list[dict]:
    """依各市場模型目標部位，算出每檔要買/賣多少。extra_cash＝各資金池額外權益（例如期貨空單未實現損益）。

    action.above_target（settings.yaml）：
      hold（預設）＝持股高於模型目標時顯示「續抱」，只在「賣出訊號」（訊號後 sell_alert_days 個交易日內、
                    且你還沒記錄賣出）或「低於目標需要買進」時才提示；
      align       ＝每天提示把實際部位對齊模型目標（差距 ≥ min_rebalance_pct）。
    """
    min_reb = float(settings.get("action", {}).get("min_rebalance_pct", 0.04))
    mode = above_target_mode(settings)
    out = []
    sleeves: dict = {}
    for code, h in settings["holdings"].items():
        if h.get("sell_only"):
            continue
        sleeves.setdefault((h["market"], h.get("cash_account")), []).append(code)
    for (mk, acct), codes in sleeves.items():
        ms = market_state.get(mk)
        if not ms:
            continue
        tgt = float(ms["target"])
        vals = {c: book.positions[c].shares * prices.get(c, (np.nan,))[0] for c in codes}
        cash = book.cash.get(acct, 0.0) + float((extra_cash or {}).get(acct, 0.0))
        invested = sum(v for v in vals.values() if v == v)
        sleeve = invested + cash
        wsum = sum(settings["holdings"][c].get("sleeve_weight", 1.0) for c in codes) or 1.0
        actual = invested / sleeve if sleeve > 0 else 0.0
        if mode == "hold":
            plan, note = _hold_plan(book, settings, codes, ms, prices, vals, cash, sleeve, actual, tgt, wsum, min_reb)
        else:
            plan, note = _align_plan(book, settings, codes, prices, sleeve, tgt, wsum, min_reb), None
        for c in codes:
            h = settings["holdings"][c]
            px = prices.get(c, (np.nan,))[0]
            lot = int(h.get("lot", 1))
            act, qty = plan.get(c, ("HOLD", 0))
            w = h.get("sleeve_weight", 1.0) / wsum
            unit = h.get("unit", "股")
            qty_txt = f"{qty / lot:,.0f} {unit}" if lot > 1 else f"{qty:,.0f} {unit}"
            out.append({
                "code": c, "market": mk, "action": act, "qty": qty, "qty_text": qty_txt,
                "price": px, "amount": qty * px if px == px else np.nan, "currency": h.get("currency"),
                "target_pct": tgt, "actual_pct": actual, "sleeve_value": sleeve, "cash": cash,
                "asset_actual_pct": (vals[c] / sleeve) if sleeve > 0 else 0.0, "asset_target_pct": tgt * w,
                "note": note, "mode": mode,
            })
    # 只賣不買（MU）
    for code, h in settings["holdings"].items():
        if not h.get("sell_only"):
            continue
        ms = market_state.get(h["market"], {})
        sh = book.positions.get(code, Position(code)).shares
        px = prices.get(code, (np.nan,))[0]
        defensive = ms.get("mode") == "DEF"
        note = None
        if mode == "hold":
            # 只在「轉空頭／黑天鵝出場」訊號後幾天內提示（記錄賣出後就消失）；其餘時間續抱
            ex = [e for e in _pending_sells(book, [code], ms) if e["kind"] in ("crash_exit", "bear_exit")]
            if sh > 0 and ex:
                act, qty = "SELL", sh
                note = f"{ex[-1]['label']}（{_md(ex[-1]['date'])} 訊號）"
            else:
                act, qty = "HOLD", 0
                if sh > 0 and defensive:
                    note = "續抱（費半空頭防守中，可擇機賣出）"
        else:
            exit_today = any(e["kind"] in ("crash_exit", "bear_exit") for e in ms.get("today_events", []))
            if sh > 0 and (defensive or exit_today):
                act, qty = "SELL", sh
            else:
                act, qty = "HOLD", 0
        out.append({"code": code, "market": h["market"], "action": act, "qty": qty,
                    "qty_text": f"{qty:,.0f} 股", "price": px, "amount": qty * px if px == px else np.nan,
                    "currency": h.get("currency"), "target_pct": None, "actual_pct": None,
                    "sell_only": True, "defensive": defensive, "note": note, "mode": mode})
    return out


def index_leverage(settings: dict, code: str) -> float:
    """持股相對「監測指數」的槓桿倍數（估算觸發價位時的 ETF 價格用；holdings 可加 index_leverage 覆寫）。"""
    h = settings["holdings"].get(code, {})
    if h.get("index_leverage") is not None:
        return float(h["index_leverage"])
    p = ((settings.get("markets") or {}).get(h.get("market")) or {}).get("proxy") or {}
    if str(p.get("symbol")) == str(code):
        return float(p.get("leverage", 1.0))
    if h.get("proxy_leverage") is not None:
        return float(h["proxy_leverage"])
    return 1.0


def _index_ref(m: dict, px_date) -> float:
    """持股報價對應的指數點位：報價日比指數收盤日新（盤中）→ 用盤中指數，否則用收盤。"""
    lv = m.get("live") or {}
    lp = lv.get("price")
    d = str(px_date)
    if lp is not None and lp == lp and len(d) == 10 and d > str(m.get("date", "")) and d >= str(lv.get("date", "")):
        return float(lp)
    return float(m["close"])


def step_trades(book: Book, settings: dict, prices: dict, markets: dict, extra_cash: dict | None = None) -> None:
    """「下一步」每個價位觸發後，依你目前的持股要買／賣幾張（股）→ 寫進 level["trade"]。

    規則與「建議動作」相同（hold／align）；ETF 價格用「指數漲跌 × 槓桿」估算到觸發價位，
    所以是預估值，觸發後實際張數以當天 README 的建議動作為準。"""
    min_reb = float((settings.get("action") or {}).get("min_rebalance_pct", 0.04))
    mode = above_target_mode(settings)
    sleeves: dict = {}
    for code, h in settings["holdings"].items():
        if not h.get("sell_only"):
            sleeves.setdefault((h["market"], h.get("cash_account")), []).append(code)
    for (mk, acct), codes in sleeves.items():
        m = markets.get(mk)
        if not m:
            continue
        so = [c for c, h in settings["holdings"].items() if h.get("sell_only") and h.get("market") == mk]
        cash = book.cash.get(acct, 0.0) + float((extra_cash or {}).get(acct, 0.0))
        wsum = sum(settings["holdings"][c].get("sleeve_weight", 1.0) for c in codes) or 1.0
        for lv in m.get("levels") or []:
            before, after = lv.get("before"), lv.get("after")
            if before is None or after is None or before != before or after != after:
                continue
            pe = {}
            for c in codes + so:
                px, d = prices.get(c, (np.nan, "—"))
                if px == px and lv.get("price"):
                    px = px * max(0.05, 1.0 + index_leverage(settings, c) * (lv["price"] / _index_ref(m, d) - 1.0))
                pe[c] = (px, d)
            vals = {c: book.positions[c].shares * pe[c][0] for c in codes}
            inv = sum(v for v in vals.values() if v == v)
            sleeve = inv + cash
            actual = inv / sleeve if sleeve > 0 else 0.0
            plan, scale, why = {}, 1.0, None
            if sleeve <= 0:
                why = "empty"
            elif mode == "align":  # 假設已照建議動作對齊模型 → 這一步的模型加減碼量；出場＝從目前持股賣到目標
                for c in codes:
                    h = settings["holdings"][c]
                    px = pe[c][0]
                    if not (px == px and px > 0):
                        continue
                    lot = int(h.get("lot", 1))
                    w = h.get("sleeve_weight", 1.0) / wsum
                    sh = book.positions[c].shares
                    ta = math.floor(after * sleeve * w / px / lot) * lot
                    dq = ta - (sh if lv["kind"] in ("exit", "crash") else math.floor(before * sleeve * w / px / lot) * lot)
                    if dq < 0 and h.get("can_sell", True):
                        q = min(-dq, int(sh // lot) * lot)
                        if q > 0:
                            plan[c] = ("SELL", q)
                    elif dq > 0 and h.get("can_buy", True):
                        plan[c] = ("BUY", dq)
                why = None if plan else "align_small"
            elif after < before - 1e-9:  # 賣出步驟：賣「目標下降的幅度」、不賣到低於目標；出場＝賣到目標
                frac = (actual - after) if lv["kind"] in ("exit", "crash") else min(before - after, actual - after)
                if actual <= after + 1e-9:
                    why = "below"
                elif frac < min_reb:
                    why = "small"
                else:
                    plan = _sell_split(book, settings, codes, pe, vals, sleeve, frac)
                    why = None if plan else "small"
            elif after > before + 1e-9:  # 買進步驟：低於觸發後目標才買，最多用完現金
                if after - actual < min_reb:
                    why = "full" if actual >= 0.995 else "above"
                else:
                    plan, scale = _buy_fill(settings, codes, pe, vals, cash, sleeve, after, wsum)
                    why = None if plan else "nocash"
            if lv["kind"] in ("exit", "crash"):  # 只賣不買（MU）：轉空頭／黑天鵝出場時全數賣出
                for c in so:
                    sh = book.positions[c].shares if c in book.positions else 0.0
                    if sh > 0:
                        plan[c] = ("SELL", sh)
            items = []
            for c, (a, q) in plan.items():
                h = settings["holdings"][c]
                lot = int(h.get("lot", 1))
                unit = h.get("unit", "股")
                px = pe.get(c, (np.nan,))[0]
                held = book.positions[c].shares if c in book.positions else 0.0
                items.append({"code": c, "action": a, "qty": q,
                              "qty_text": f"{q / lot:,.0f} {unit}" if lot > 1 else f"{q:,.0f} {unit}",
                              "amount": q * px if px == px else float("nan"), "currency": h.get("currency"),
                              "all": a == "SELL" and q >= held - 1e-9})
            lv["trade"] = {"mode": mode, "before": before, "after": after, "actual": actual, "scale": scale,
                           "min_reb": min_reb, "why": None if items else why, "items": items}


def upcoming_vests(settings: dict, asof: date | None = None, n: int = 6) -> pd.DataFrame:
    vs = load_vest_schedule(settings)
    t = pd.Timestamp(asof or date.today())
    return vs[vs["vest_date"] > t].head(n)
