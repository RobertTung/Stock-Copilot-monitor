"""命令列入口。

  python -m monitor update               # 抓資料 → (必要時回測) → 產生 snapshot、圖表、README
  python -m monitor update --mode offline --backtest skip
  python -m monitor backtest             # 強制重新回測＋組合最佳化
  python -m monitor import 檔案.csv       # 匯入自己下載的歷史日K（例如 Investing.com 加權指數）
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta

from . import backtest as B
from . import data as D
from . import engine as E
from . import report as R
from .config import IMG_DIR, STATE_DIR, TZ_NY, TZ_TW, load_settings


def _open_markets() -> set:
    """目前盤中的市場（盤中只更新文字，收盤後才重畫走勢圖，避免 repo 圖檔快速膨脹）。"""
    tw = datetime.now(TZ_TW)
    ny = datetime.now(TZ_NY)
    out = set()
    if tw.weekday() < 5 and (9 * 60) <= tw.hour * 60 + tw.minute <= (13 * 60 + 35):
        out.add("TW")
    if ny.weekday() < 5 and (9 * 60 + 30) <= ny.hour * 60 + ny.minute <= (16 * 60):
        out.add("US")
    return out


def _need_backtest(settings: dict, data: dict, summary: dict) -> bool:
    if not summary or not summary.get("markets"):
        return True
    try:
        gen = datetime.strptime(summary["generated_at"], "%Y-%m-%d %H:%M").replace(tzinfo=TZ_TW)
        if datetime.now(TZ_TW) - gen > timedelta(days=7):
            return True
    except Exception:  # noqa: BLE001
        return True
    longest = max(settings["backtest"]["windows_years"])
    for mk in settings["markets"]:
        px = data["markets"][mk]["index"]
        if px is None or len(px) < 300:
            continue
        sm = summary["markets"].get(mk)
        if not sm:
            return True
        span = (px.index[-1] - px.index[0]).days / 365.25
        if not sm.get("full_history") and span >= 0.9 * longest:
            return True
        # 上次最佳化時沒有籌碼資料、現在有了 → 再最佳化一次（把籌碼濾網納入比較）
        if sm.get("chips_included") is False and _chip_years_now(data, mk) >= min(settings["backtest"]["windows_years"]):
            return True
    return False


def _chip_years_now(data: dict, mk: str) -> float:
    ch = data["markets"][mk].get("chips")
    if ch is None or getattr(ch, "empty", True):
        return 0.0
    cols = [c for c in B.CHIP_COLS if c in ch.columns]
    return float(ch[cols].notna().any(axis=1).sum()) / 245.0 if cols else 0.0


def cmd_update(args) -> int:
    settings = load_settings()
    data = D.load_all(settings, mode=args.mode)
    summary = B.load_summary()
    ran_bt = False
    if args.backtest == "force" or (args.backtest == "auto" and _need_backtest(settings, data, summary)):
        print("▶ 執行回測與組合最佳化…", flush=True)
        try:
            summary = B.run_backtests(settings, data, optimize_markets=True)
            ran_bt = True
        except Exception as e:  # noqa: BLE001 — 回測出錯也要繼續更新每日監測看板
            import traceback
            traceback.print_exc()
            print(f"⚠️ 回測失敗，沿用上一次結果：{e}", flush=True)
            data.setdefault("status", []).append(("warn", f"回測失敗，沿用上一次結果：{e}"))
    snap = E.analyze(settings, data)
    E.save_snapshot(snap)
    existing = {p.stem.replace("chart_", "").replace("backtest_", "bt_"): p for p in IMG_DIR.glob("*.png")}
    if args.charts == "always":
        mk_draw, bt_draw = set(snap["markets"]), True
    elif args.charts == "auto":
        # 各市場收盤後才重畫走勢圖（例如台北 09:00 畫美股、23:00 畫台股）；回測圖只在本次有回測或缺圖時重畫
        open_now = _open_markets()
        mk_draw = {mk for mk in snap["markets"] if mk not in open_now or mk not in existing}
        bt_draw = ran_bt or any(f"bt_{mk}" not in existing for mk in (summary or {}).get("markets", {}))
    else:
        mk_draw, bt_draw = set(), False
    charts = dict(existing)
    if mk_draw or bt_draw:
        charts.update(R.make_charts(snap, summary, markets=mk_draw, backtest=bt_draw))
    R.write_readme(R.build_readme(settings, snap, summary, charts))
    D.dump_status_json(STATE_DIR / "data_status.json")
    for mk, m in snap["markets"].items():
        print(f"{m['flag']} {m['index_name']} {m['close']:,.2f} → {m['status']['emoji']} {m['status']['title']}，目標 {m['target']:.0%}")
    for s in snap["suggestions"]:
        print(f"   {s['code']}: {s['action']} {s['qty_text'] if s['action'] != 'HOLD' else ''}")
    return 0


def cmd_backtest(args) -> int:
    settings = load_settings()
    data = D.load_all(settings, mode=args.mode)
    B.run_backtests(settings, data, optimize_markets=not args.no_optimize)
    return 0


def cmd_sweep(args) -> int:
    """只微調「調節比例 × 左側分批間距」（以目前使用中的組合為基礎），並套用結果。"""
    settings = load_settings()
    data = D.load_all(settings, mode=args.mode)
    B.run_backtests(settings, data, optimize_markets=False, sweep_only=True)
    return 0


def cmd_import(args) -> int:
    """匯入 CSV：檢查品質 → 複製到 data/import/ → 合併進快取（自備資料優先）。"""
    from . import importer as I

    ok = True
    for p in args.files:
        try:
            r = I.import_csv(p, symbol=args.symbol, force=args.force)
        except (I.ImportErrorCSV, FileNotFoundError) as e:
            print(f"❌ {e}")
            ok = False
            continue
        print(f"✅ {r['file']} → {r['symbol']}：{r['rows']:,} 筆（{r['start']} ~ {r['end']}，{r['years']} 年）")
        if r.get("overlap_rows"):
            print(f"   與既有資料重疊 {r['overlap_rows']:,} 天，收盤差異 中位數 {r['overlap_median_diff']:.3%}、"
                  f"最大 {r['overlap_max_diff']:.3%}（>0.5% 的有 {r['overlap_rows_diff_over_0.5pct']} 天）")
        if r["gaps_over_14d"]:
            print(f"   ⚠️ 超過 14 天沒有資料：{', '.join(r['gaps_over_14d'][:8])}")
        if r["big_moves_over_12pct"]:
            print(f"   ⚠️ 單日漲跌超過 12%（請確認是否正確）：{', '.join(r['big_moves_over_12pct'][:8])}")
        print(f"   快取現在：{r['cache_rows']:,} 筆（{r['cache_start']} ~ {r['cache_end']}）")
    if ok:
        print("下一步：python -m monitor backtest（或到 GitHub Actions 執行 🧪 Backtest）")
    return 0 if ok else 1


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="monitor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("update")
    u.add_argument("--mode", default="full", choices=["full", "recent", "offline"])
    u.add_argument("--backtest", default="auto", choices=["auto", "force", "skip"])
    u.add_argument("--charts", default="always", choices=["always", "auto", "never"],
                   help="auto＝該市場盤中不重畫走勢圖、回測圖只在有回測時重畫")
    u.set_defaults(func=cmd_update)
    b = sub.add_parser("backtest")
    b.add_argument("--mode", default="full", choices=["full", "recent", "offline"])
    b.add_argument("--no-optimize", action="store_true")
    b.set_defaults(func=cmd_backtest)
    sw = sub.add_parser("sweep", help="參數掃描：調節比例 × 左側分批間距")
    sw.add_argument("--mode", default="full", choices=["full", "recent", "offline"])
    sw.set_defaults(func=cmd_sweep)
    im = sub.add_parser("import", help="匯入自己下載的歷史日K CSV（Investing.com / Yahoo / 證交所格式）")
    im.add_argument("files", nargs="+")
    im.add_argument("--symbol", default=None, help="代號，例如 ^TWII；不填則由檔名判斷")
    im.add_argument("--force", action="store_true", help="與既有資料差異過大時仍強制匯入")
    im.set_defaults(func=cmd_import)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
