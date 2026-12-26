#!/usr/bin/env python3
"""Build pre-market report (md + html + charts) from scan_result.json.
Probability references always carry: full-period, 2017+, and friction-net
values, with sample-in-iteration caveats (audit 2026-12-18; survivorship
rerun same day measured near-zero). Exit guidance section added 2026-12-18
evening per trailing-stop study: 15% trailing / 60d / invalidation, plus
20-day time check as shadow candidate (not part of frozen definition).
2026-12-22 presentation-only upgrade (caliber-1 operability, endu approved):
forming names carry derived trigger zone / invalidation / distance and are
ranked by distance to trigger (platform top 5 only); subjective holdings
carry stop distance, invalidation breach flag, 20-day checkpoint date and
15% trailing line; subjective-ledger scoring note added. Signal definition,
dedup and parameters untouched; no ledger connection.
2026-12-22 fixes (presentation/accounting only, frozen definitions
untouched): subjective positions aggregate per independent cycle (a buy
after clearing restarts cost / buy date / holding-day count / stop);
trades after the report date never enter a historical report; VCP
structural stop vs backtest fixed-7.5% stop and trailing-line intraday
high vs highest close are labelled as non-interchangeable calibers.
Pure aggregation logic lives at module level and is unit-tested in
test_build_report.py; importing this module does not build a report.
Usage: build_report.py [YYYY-MM-DD] [out_dir]  (default: latest daily dir;
out_dir overrides where report/charts are written, inputs still read from
daily/<date>, so a sample run need not overwrite the historical report)"""
import os, sys, json, base64, html, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signals as S

BASE = S.BASE

# ---- caliber notes (presentation only; frozen definitions untouched) ----
# Two pairs of lines look alike but are NOT interchangeable, so the report
# labels which caliber each printed number uses (2026-12-22 fix):
#   VCP stop: the scan prints the structural contraction low, while the
#     backtest / probability reference uses a fixed 7.5% stop.
#   15% trailing: the backtest protect line uses the highest CLOSE,
#     while the subjective-holding reference line uses the intraday HIGH.
VCP_CALIBER_NOTE = (
    "口径标注（两条止损线不互用）：上表「收缩低点（结构位）」是最后一腿收缩低点"
    "（结构失效位，daily/signals.py vcp_scan 的 stop）；回测与下方概率参考里 VCP 止损"
    "是固定7.5%（signal_reference_v2 按信号日收盘×0.925，executable/systematic 按买入价"
    "×0.925；「止损宽中位7.5%」即此口径），不是收缩低点。拿结构位当回测止损、或拿"
    "固定7.5%当结构失效位，R 与胜率都会读错；实盘用哪条须事前定死并单独记账，"
    "报告里不混用、不互相替代。")
TRAILING_CALIBER_NOTE = (
    "口径标注（两条移动线不互用）：回测的15%移动线是 0.85×持仓期最高收盘价"
    "（protect=max(止损, 该线)，盘中低点触及出场，trailing_stop_report.md 同口径）；"
    "上方主观持仓段打印的15%移动线是报告参考口径，0.85×本周期买入以来盘中最高价"
    "（含买入日与当日盘中高点）。盘中最高价≥最高收盘价，报告线只会更高、更早报警，"
    "不能拿它去对回测的 R/胜率，也不能把回测线当成持仓段那条线读。")

# ---- subjective ledger aggregation (pure, no I/O; see test_build_report.py) ----
def _cycle_cost(cyc):
    bought = sum(sh for _, sh in cyc["buys"])
    return sum(pr * sh for pr, sh in cyc["buys"]) / bought if bought else None

def aggregate_subjective_positions(tx, report_date):
    """Aggregate subjective-ledger transactions into positions as of a date.

    Rules (2026-12-22 fix):
    - Only trades dated <= report_date count; a historical report must
      not see later buys/reductions (no look-ahead from the ledger).
    - Each stock's holding splits into independent cycles: once the
      remaining shares reach 0, the next buy opens a NEW cycle and
      cost / buy dates / holding-day anchor / stop / form / realized
      P&L / transaction list all restart from that buy. A previous
      cycle never leaks into the current cycle's numbers.
    - Within a cycle, cost is the share-weighted average of the cycle's
      buys (reductions do not change it; same caliber as before).
    - 剩余股数, when present on a row, is authoritative for remaining
      shares; otherwise buys add and reductions/sells subtract.
    Returns one dict per stock seen up to report_date, in first-appearance
    order, describing its latest cycle plus ledger totals up to that date
    (n_buy / n_sell / realized_total / closed_cycles / past_cycles).
    """
    cutoff = pd.Timestamp(report_date)
    if tx is None or len(tx) == 0:
        return []
    tx = tx.copy()
    # Unparseable dates raise: never silently drop a ledger trade.
    tx["_date"] = pd.to_datetime(tx["日期"])
    tx = tx[tx["_date"] <= cutoff]
    if len(tx) == 0:
        return []
    # Chronological; ledger order breaks same-day ties (sell-then-rebuy
    # on one day is a new cycle, buy-then-sell is one flat cycle).
    tx = tx.sort_values("_date", kind="stable")
    positions, order = {}, []
    for _, t in tx.iterrows():
        code = str(t["代码"]).zfill(6)
        if code not in positions:
            positions[code] = dict(code=code, name=t["名称"], n_buy=0, n_sell=0,
                                   realized_total=0.0, closed_cycles=0,
                                   past_cycles=[], cycle=None)
            order.append(code)
        pos = positions[code]
        if pd.notna(t.get("名称")) and str(t["名称"]) != "":
            pos["name"] = t["名称"]
        action = str(t.get("动作", "买入"))
        price = float(t["成交价"]) if "成交价" in tx.columns else float(t["买入价"])
        shares = int(t["股数"])
        date_str = t["_date"].strftime("%Y-%m-%d")
        realized = t.get("已实现盈亏元")
        realized = float(realized) if pd.notna(realized) and str(realized) != "" else 0.0
        pos["realized_total"] += realized
        cyc = pos["cycle"]
        if cyc is None or (action == "买入" and cyc["remaining"] <= 0):
            if cyc is not None:  # archive the cleared cycle, start fresh
                cyc["cost"] = _cycle_cost(cyc)
                pos["past_cycles"].append(cyc)
                pos["closed_cycles"] += 1
            form = t.get("形态状态", "")
            cyc = dict(cycle_no=len(pos["past_cycles"]) + 1, buys=[], buy_dates=[],
                       realized=0.0, remaining=0, stop=None, cycle_start=date_str,
                       form=form if pd.notna(form) else "", txns=[])
            pos["cycle"] = cyc
        cyc["txns"].append(f"{date_str}{action}{shares}股@{price:.2f}")
        cyc["realized"] += realized
        if action == "买入":
            cyc["buys"].append((price, shares))
            cyc["buy_dates"].append(date_str)
            pos["n_buy"] += 1
        else:
            pos["n_sell"] += 1
        if "剩余股数" in tx.columns and pd.notna(t["剩余股数"]):
            cyc["remaining"] = int(t["剩余股数"])
        elif action == "买入":
            cyc["remaining"] += shares
        else:
            cyc["remaining"] -= shares
        if pd.notna(t.get("止损")) and str(t.get("止损")) != "":
            cyc["stop"] = float(t["止损"])
    out = []
    for code in order:
        pos = positions[code]
        cyc = pos.pop("cycle")
        cyc["cost"] = _cycle_cost(cyc)
        cyc["first_date"] = cyc["cycle_start"]
        if cyc["remaining"] <= 0:  # latest cycle already flat counts too
            pos["closed_cycles"] += 1
        out.append({**pos, **cyc})
    return out

def load_subjective_positions(path, report_date):
    """Read the subjective ledger CSV and aggregate as of report_date."""
    if not os.path.exists(path):
        return []
    tx = pd.read_csv(path, dtype={"代码": str})
    return aggregate_subjective_positions(tx, report_date)

def holding_trading_days(bar_dates, buy_date, report_date):
    """Trading days held in the current cycle: buy day = day 0, count
    bars in (buy_date, report_date]. Anchored on the cycle's first buy,
    so a cleared-then-reopened cycle restarts the count."""
    buy, rep = pd.Timestamp(buy_date), pd.Timestamp(report_date)
    return int(sum(1 for d in bar_dates if buy < pd.Timestamp(d) <= rep))

def main():
    date = sys.argv[1] if len(sys.argv) > 1 else sorted(
        os.path.basename(d) for d in glob.glob(os.path.join(BASE, "daily", "20*")))[-1]
    IN = os.environ.get("PULLBACK_RUN") or os.path.join(BASE, "daily", date)
    OUT = sys.argv[2] if len(sys.argv) > 2 else IN
    os.makedirs(OUT, exist_ok=True)
    res = json.load(open(os.path.join(IN, "scan_result.json")))
    if res["cut"] != date:
        raise ValueError("报告日期与扫描截止日期不符")
    local = bool(os.environ.get("PULLBACK_RUN"))

    def bar_path(sym):
        if local:
            return os.path.join(os.environ["PULLBACK_BARS"], sym + ".parquet")
        return os.path.join(S.DATA, sym + ".pkl")

    def read_bars(path):
        if local:
            return pd.read_parquet(path)
        return S.qfq_df(*S.load_raw(path), min_bars=200)

    def find_symbol(code):
        return next((p + code for p in ("sh", "sz", "bj")
                     if os.path.isfile(bar_path(p + code))), None)
    mkt = pd.read_csv(os.path.join(IN, "market.csv"), parse_dates=["date"]).tail(250)

    # ---- forming trigger derivation (presentation only, from existing fields) ----
    def platform_zone(x):
        """Confirmation price zone implied by the frozen platform definition:
    width=(E-P)/E in [3%,6%) and confirmation close E below breakout-day
    close, i.e. E in [P/0.97, min(P/0.94, close_t0)). Price condition only;
    volume/TR/ATR gates are separate (see the missing column). A zone with
    lo>=hi is empty: that anchor can never confirm on price."""
        lo, hi, c = x["P"] / 0.97, min(x["P"] / 0.94, x["close_t0"]), x["close"]
        if lo >= hi:
            return dict(lo=lo, hi=hi, dist=None, label="确认价区为空，此锚点价格条件无解")
        if c < lo:
            d = lo / c - 1
            return dict(lo=lo, hi=hi, dist=d, label=f"需涨{d:.1%}（+{lo-c:.2f}元）至{lo:.2f}")
        if c >= hi:
            d = 1 - hi / c
            return dict(lo=lo, hi=hi, dist=d, label=f"需回落{d:.1%}（-{c-hi:.2f}元）至{hi:.2f}下方")
        return dict(lo=lo, hi=hi, dist=0.0, label="现价已在确认价区内（距触发0）")

    def platform_ranked(rows):
        """Nearest-to-trigger first; empty-zone anchors last; ties by fewer
    missing gates. Returns [(row, zone), ...]."""
        pairs = [(x, platform_zone(x)) for x in rows]
        return sorted(pairs, key=lambda p: (p[1]["dist"] is None,
                                            p[1]["dist"] if p[1]["dist"] is not None else 0.0,
                                            p[0].get("n_miss", 99)))

    def trough_trigger(x):
        """MA20 reference price derived from close and gap_ma20 (close/MA20-1).
    MA20 moves daily, so this is a reference trigger, not a fixed price."""
        ma20 = x["close"] / (1 + x["gap_ma20"])
        return ma20, ma20 / x["close"] - 1

    # ---- probability reference: full / 2017+ / friction-net ----
    detail = pd.read_csv(os.path.join(BASE, "results", "signal_reference_v2_detail.csv"), parse_dates=["date"])
    execs = pd.read_csv(os.path.join(BASE, "results", "executable_signals.csv"), parse_dates=["signal_date"])
    FORMS = [("平台均衡", "平台", "platform"), ("VCP严格", "VCP", "vcp"), ("trough长底部", "trough", "trough")]
    prob = {}
    for form, eform, key in FORMS:
        d = detail[detail.form == form]
        d17 = d[d.date.dt.year >= 2017]
        e = execs[execs.form == eform]
        e17 = e[e.signal_date.dt.year >= 2017]
        def p(x):
            return dict(n=len(x), touch10_20=float((x.mfe20 >= .10).mean()),
                        tp10=float((x.tp10_outcome == "tp").mean()),
                        sl=float((x.tp10_outcome == "sl").mean()),
                        r=float(x.r.mean()))
        prob[key] = dict(full=p(d), late=p(d17),
                         r_net=float(e["r_中性0.30%"].mean()),
                         r_net17=float(e17["r_中性0.30%"].mean()),
                         stop_w=float(d.stop_width.median()))

    def prob_line(key):
        q = prob[key]
        return (f"历史参考（样本内迭代读作上限；幸存者偏差已补退市/ST重跑、实测近零）：20日摸+10% "
                f"全期{q['full']['touch10_20']:.0%} / 2017后{q['late']['touch10_20']:.0%}；"
                f"60日内先摸+10% 全期{q['full']['tp10']:.0%} vs 先摸止损{q['full']['sl']:.0%}，"
                f"2017后{q['late']['tp10']:.0%} vs {q['late']['sl']:.0%}；"
                f"R全期{q['full']['r']:+.2f} / 2017后{q['late']['r']:+.2f}，"
                f"扣中性摩擦(0.30%)后{q['r_net']:+.2f} / 2017后{q['r_net17']:+.2f}；"
                f"止损宽中位{q['stop_w']:.1%}。参考价为信号日收盘，不可成交，概率偏乐观。")

    # ---- market state chart: CSI All Share (000985) + breadth ----
    m = res["mkt"]; idx = res.get("index", {})
    csi_path = os.path.join(IN, "index_csi000985.csv")
    if idx.get("source") == "csi000985_tencent" and os.path.exists(csi_path):
        csi = pd.read_csv(csi_path, parse_dates=["date"]).tail(250)
        chart = csi.rename(columns={"close": "idx"})[["date", "idx", "ma20", "ma60", "dd250"]]
        chart = chart.merge(mkt[["date", "breadth60"]], on="date", how="left")
        idx_label, dd_show, ret_show = "中证全指(000985)", idx["dd250"], idx["ret"]
    else:
        chart = mkt
        idx_label, dd_show, ret_show = "全市场等权指数(中证全指拉取失败回退)", m["dd250"], m["ret"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1, 1], hspace=0.08))
    ax = axes[0]
    ax.plot(chart.date, chart.idx, color="#1565c0", lw=1.4, label=idx_label)
    ax.plot(chart.date, chart.ma60, color="#ef6c00", lw=1.2, label="MA60")
    ax.plot(chart.date, chart.ma20, color="#9e9e9e", lw=0.8, ls="--", label="MA20")
    ax.set_ylabel("指数"); ax.legend(loc="lower left", fontsize=9); ax.grid(alpha=0.25)
    ax.set_title(f"市场状态：{res['state']}（{date} 收盘）  距250日高 {dd_show:.1%}  "
                 f"breadth {m['breadth60']:.0%}  今日{ret_show:+.2%}", fontsize=12)
    ax = axes[1]
    ax.fill_between(chart.date, chart.dd250 * 100, 0, color="#c62828", alpha=0.35)
    ax.axhline(-20, color="#c62828", ls="--", lw=1); ax.axhline(-10, color="#9e9e9e", ls=":", lw=1)
    ax.text(chart.date.iloc[3], -19, "熊末线 -20%", color="#c62828", fontsize=9)
    ax.set_ylabel("距250日高 %"); ax.grid(alpha=0.25)
    ax = axes[2]
    ax.plot(chart.date, chart.breadth60 * 100, color="#2e7d32", lw=1.3)
    ax.axhline(50, color="#9e9e9e", ls="--", lw=1)
    ax.fill_between(chart.date, chart.breadth60 * 100, 50, where=chart.breadth60 > 0.5,
                    color="#2e7d32", alpha=0.25)
    ax.fill_between(chart.date, chart.breadth60 * 100, 50, where=chart.breadth60 <= 0.5,
                    color="#c62828", alpha=0.20)
    ax.set_ylabel("breadth %\n(站上MA60)"); ax.grid(alpha=0.25)
    fig.text(0.01, 0.005, "适用环境：平台回踩/VCP 适合强势·震荡（顺势）；trough长底部适合熊末深跌（逆势等确认）。",
             fontsize=9, color="#424242")
    fig.subplots_adjust(bottom=0.10, top=0.93, left=0.10, right=0.97)
    plt.savefig(os.path.join(OUT, "market_state.png"), dpi=130); plt.close()

    # ---- K-line charts from qfq data (same caliber as signals) ----
    def kchart(sym, title, lines, fn):
        df = read_bars(bar_path(sym))
        df = df[df.date <= pd.Timestamp(date)].tail(120).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(11, 4.6))
        for j, row in df.iterrows():
            col = "#d32f2f" if row.close >= row.open else "#2e7d32"
            ax.plot([j, j], [row.low, row.high], color=col, lw=0.7)
            ax.add_patch(Rectangle((j - 0.35, min(row.open, row.close)), 0.7,
                                   max(abs(row.close - row.open), row.close * 0.0005), color=col))
        for w in (20, 60):
            ax.plot(df.close.rolling(w).mean().values, lw=1, label=f"MA{w}")
        for price, label, col in lines:
            ax.axhline(price, color=col, ls=":", lw=1.4)
            ax.text(0, price * 1.01, label, color=col, fontsize=9)
        ax.set_title(title, fontsize=10.5)
        ticks = list(range(0, len(df), 20))
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(df.date[t].date()) for t in ticks], rotation=25, fontsize=8)
        ax.legend(fontsize=8); ax.grid(alpha=0.2); plt.tight_layout()
        plt.savefig(os.path.join(OUT, fn), dpi=130); plt.close()
        return fn

    charts = ["market_state.png"]
    p_ranked = platform_ranked(res["platform_forming"])
    p_top5 = [(x, z) for x, z in p_ranked if z["dist"] is not None][:5]
    p_empty_n = sum(1 for _, z in p_ranked if z["dist"] is None)
    t_ranked = sorted(res["trough_form"], key=lambda x: -x["gap_ma20"])
    if p_top5:
        f, fz = p_top5[0]
        charts.append(kchart(f["sym"],
            f"{f['sym'][2:]} {f['name']}  平台形成中距确认价区最近（未确认，启发式）现价{f['close']:.2f}  {fz['label']}  还差：{f['missing']}",
            [(f["P"], f"pivot/失效位 P={f['P']:.2f}", "purple"),
             (fz["lo"], f"确认价区下限{fz['lo']:.2f}", "blue"),
             (fz["hi"], f"确认价区上限{fz['hi']:.2f}", "blue")],
            f"kline_{f['sym']}.png"))
    if t_ranked:
        f = t_ranked[0]
        charts.append(kchart(f["sym"],
            f"{f['sym'][2:]} {f['name']}  trough形成中（未确认，启发式）现价{f['close']:.2f}  距MA20 {f['gap_ma20']:.1%}，等放量站上MA20确认",
            [(f["stop"], f"失效位(20日低点)={f['stop']:.2f}", "purple")],
            f"kline_{f['sym']}.png"))

    # subjective holdings (separate ledger, never in forward record).
    # Aggregation is per independent cycle and cut off at the report date:
    # trades after `date` never enter a historical report, and a buy after
    # clearing opens a new cycle (cost/buy date/holding days restart). See
    # aggregate_subjective_positions at module level; test_build_report.py.
    subj_positions = load_subjective_positions(
        os.path.join(BASE, "quiz", "subjective_trades.csv"), date)
    for pos in subj_positions:
        if pos["remaining"] <= 0:
            continue
        code = pos["code"]
        sym = find_symbol(code)
        fn = f"kline_{sym}.png" if sym else None
        if sym and fn not in charts:
            form = next((x for x in res["platform_forming"] if x["sym"] == sym), None)
            lines = ([(pos["cost"], f"本周期成本{pos['cost']:.2f} 余{pos['remaining']}股", "blue")]
                     if pos["cost"] is not None else [])
            if pos["stop"] is not None:
                lines.append((pos["stop"], f"止损{pos['stop']:.2f}", "red"))
            if form:
                lines.append((form["P"], f"形成中pivot={form['P']:.2f}", "purple"))
            charts.append(kchart(sym, f"{code} {pos['name']}  主观持仓（单独记账）", lines, fn))

    # ---- report md ----
    cov = res["cover"]
    def sig_rows(rows, kind):
        out = []
        for x in rows:
            if kind == "trough":
                cur = x.get("close_now")
                chg = f"{cur:.2f} ({cur/x['close']-1:+.1%})" if cur else "-"
                out.append(f"| {x['date'][5:]} | {x['sym'][2:]} {x['name']} | {x['close']:.2f} | {chg} | {x['stop']:.2f} | RS距高{x['rs_dd60']:.0%} |")
            elif kind == "platform":
                out.append(f"| {x['date'][5:]} | {x['sym'][2:]} {x['name']} | {x['E']:.2f} | {x['P']:.2f} | {x['width']:.1%} |")
            else:
                out.append(f"| {x['date'][5:]} | {x['sym'][2:]} {x['name']} | {x['close']:.2f} | {x['pivot']:.2f} | {x['stop']:.2f} | {x['stop_fixed']:.2f} | {x['depths']} |")
        return "\n".join(out) if out else "| - | 无 |" + " - |" * {"platform": 3, "vcp": 5, "trough": 4}[kind]

    def trough_row(x):
        ma20, need = trough_trigger(x)
        return (f"| {x['sym'][2:]} {x['name']} | {x['close']:.2f} | {ma20:.2f}（MA20参考） "
                f"| 需涨{need:.1%}（+{ma20-x['close']:.2f}元）站上MA20 | {x['stop']:.2f} "
                f"| 量比{x['volr']:.2f} | RS距高{x['rs_dd60']:.0%} |")
    form_rows = "\n".join(trough_row(x) for x in t_ranked[:8]) or "| - | 无 | - | - | - | - | - |"
    pform_rows = "\n".join(
        f"| {x['sym'][2:]} {x['name']} | {x['close']:.2f} | {z['lo']:.2f}–<{z['hi']:.2f} "
        f"| {z['label']} | {x['P']:.2f} | {x['missing']} | 窗口剩{x['days_left']}日 |"
        for x, z in p_top5) or "| - | 无价格区非空的形成中 | - | - | - | - | - |"

    # ---- subjective holding status + linkage (separate ledger, never in
    # forward record). Linkage = stop distance / invalidation breach flag /
    # 20-trading-day checkpoint / 15% trailing line, all derived from the
    # position's own bars up to the report date; missing inputs are stated,
    # never invented. Checkpoint caliber: buy day = day 0, checkpoint is the
    # 20th trading day after buying (same caliber as the exit-reference
    # 20-day check); future dates estimated on business days, holidays aside.
    subj_lines = []
    report_dt = pd.Timestamp(date)
    for pos in subj_positions:
        code, cost, stop, shares = pos["code"], pos["cost"], pos["stop"], pos["remaining"]
        sym = find_symbol(code)
        path = bar_path(sym) if sym else None
        close_now, bars = None, None
        if path:
            bars = read_bars(path)
            bars = bars[bars.date <= report_dt]
            if len(bars):
                close_now = float(bars.close.iloc[-1])
        form = next((x for x in res["platform_forming"] if x["sym"][2:] == code), None)
        conf = next((x for x in res["platform_sig"] if x["sym"][2:] == code), None)
        pivot = conf["P"] if conf else (form["P"] if form else None)
        if conf:
            status = f"已确认（确认日{conf['date']}，确认价{conf['E']:.2f}，失效位pivot {conf['P']:.2f}）"
        elif form:
            fz = platform_zone(form)
            zone_text = (f"确认价区{fz['lo']:.2f}–<{fz['hi']:.2f}，{fz['label']}"
                         if fz["dist"] is not None else
                         f"名单所列锚点确认价区为空（须落{fz['lo']:.2f}以上且低于突破日收盘"
                         f"{form['close_t0']:.2f}，无解），此锚点不可能确认、只能等新锚点")
            status = (f"仍是平台形成中、未确认（突破日{form['t0_date']}，pivot/失效位{form['P']:.2f}，"
                      f"{zone_text}，还差：{form['missing']}，窗口剩{form['days_left']}日）")
        else:
            status = "不在本次平台形成中/近15日确认名单里（窗口可能已过或结构已失效，需人工核对）"
        txn_text = "；".join(pos["txns"])
        cycle_tag = (f"第{pos['cycle_no']}周期（前{pos['cycle_no'] - 1}个周期已清仓，"
                     f"成本/买入日/持仓天数自{pos['cycle_start']}重新起算）："
                     if pos["cycle_no"] > 1 else "")
        cost_text = (f"本周期成本{cost:.2f}" if cost is not None
                     else "本周期成本缺（账本无买入行，不臆测）")
        realized_text = f"已实现盈亏约{pos['realized']:+.0f}元（未计费用）；" if pos["realized"] else ""
        stop_text = (f"止损{stop:.2f}" if stop is not None else "止损未告知（不臆测）")
        if shares <= 0:
            subj_lines.append(f"- {code} {pos['name']}：{cycle_tag}{txn_text}，已清仓。{realized_text}"
                              f"主观交易单独记账，不进冻结定义前瞻记录。")
            continue
        if close_now is None:
            subj_lines.append(f"- {code} {pos['name']}：{cycle_tag}{txn_text}，现余{shares}股，{cost_text}，"
                              f"{stop_text}。{realized_text}最新收盘价未取到，确认状态：{status}。")
            continue
        pnl_text = (f"距本周期成本{close_now / cost - 1:+.2%}"
                    f"（浮动盈亏约{(close_now - cost) * shares:+.0f}元，未计费用）"
                    if cost is not None else "距成本：本周期成本缺，无法算")
        alerts = []
        if stop is not None and close_now <= stop:
            alerts.append("【⚠已破止损】")
        if pivot is not None and close_now <= pivot:
            alerts.append("【⚠已破失效位】")
        dist_stop = (f"距止损{(close_now-stop)/close_now:.2%}（现价高出止损{close_now-stop:.2f}元）"
                     if stop is not None else "距止损：止损未告知，缺")
        if pivot is None:
            dist_pivot = "失效位：不在形成中/确认名单，缺（不编造）"
        elif close_now <= pivot:
            dist_pivot = f"失效位pivot {pivot:.2f}，现价已在其下方{abs(close_now-pivot):.2f}元"
        else:
            dist_pivot = (f"距失效位pivot {pivot:.2f}还有{(close_now-pivot)/close_now:.2%}"
                          f"（高出{close_now-pivot:.2f}元），未破")
        # buy_dates are current-cycle only, so checkpoint / trailing high /
        # holding-day count all anchor on this cycle's first buy.
        buy_dt = pd.Timestamp(min(pos["buy_dates"])) if pos["buy_dates"] else None
        holding_text = ""
        if buy_dt is None or bars is None:
            checkpoint = "20日检查点：本周期买入日期缺，无法推算"
            trailing = "15%移动线[盘中最高价口径]：待跟踪（无买入后行情数据）"
        else:
            after = bars[bars.date > buy_dt]
            elapsed = holding_trading_days(bars.date, buy_dt, report_dt)
            holding_text = (f"本周期首买{pos['buy_dates'][0]}，已持仓{elapsed}个交易日"
                            f"（买入日记第0日）；")
            if elapsed >= 20:
                cp_date = after.date.iloc[19]
                hi20 = float(after.high.iloc[:20].max())
                hi20_text = (f"20日内盘中最高涨幅{hi20/cost-1:+.1%}"
                             f"（前复权盘中最高价{hi20:.2f}对本周期成本）"
                             if cost is not None else
                             f"20日内盘中最高价{hi20:.2f}（前复权，成本缺不算涨幅）")
                checkpoint = (f"20日检查点{cp_date.date()}已到（本周期买入后第20个交易日），"
                              f"{hi20_text}")
            else:
                base = max(report_dt, buy_dt)
                est = np.busday_offset(base.date(), 20 - elapsed, roll="forward")
                checkpoint = (f"20日检查点约{est}（本周期买入日记第0日、其后第20个交易日；"
                              f"已过{elapsed}个交易日、还剩{20-elapsed}个，日期按工作日推算未扣节假日）")
            since = bars[bars.date >= buy_dt]
            if not len(since):
                trailing = "15%移动线[盘中最高价口径]：待跟踪（本周期买入后尚无行情数据入账，不编造高点）"
            else:
                hi = float(since.high.max())
                line = hi * 0.85
                if cost is not None and hi <= cost:
                    trailing = (f"15%移动线[盘中最高价口径]：本周期买入以来盘中最高{hi:.2f}"
                                f"（含买入日、前复权）未超本周期成本，"
                                f"移动线参考{line:.2f}暂不生效，以止损为准")
                elif stop is not None and line <= stop:
                    trailing = (f"15%移动线[盘中最高价口径]：本周期买入以来盘中最高{hi:.2f}，"
                                f"移动线{line:.2f}低于止损{stop:.2f}，暂以止损为准")
                else:
                    trailing = (f"15%移动线[盘中最高价口径]：本周期买入以来盘中最高{hi:.2f}，"
                                f"移动线{line:.2f}（现价距线{close_now/line-1:+.1%}）")
                    if close_now <= line:
                        alerts.append("【⚠已破15%移动线（盘中最高价口径）】")
        subj_lines.append(
            f"- {''.join(alerts)}{code} {pos['name']}：{cycle_tag}{txn_text}，现余{shares}股，{cost_text}，{stop_text}。"
            f"{holding_text}{realized_text}最新收盘{close_now:.2f}，{pnl_text}；{dist_stop}；{dist_pivot}；{checkpoint}；{trailing}。"
            f"确认状态：{status}。入场时记录的形态状态：{pos['form']}。"
            f"形成中名单每股只留最接近确认的一个锚点，锚点与入场记录不同不代表已确认。"
            f"只报状态，不下买卖指令；主观交易单独记账，不进冻结定义前瞻记录。")
    subj_section = "\n".join(subj_lines) if subj_lines else "- 无已告知的主观持仓。"
    subj_open = [p for p in subj_positions if p["remaining"] > 0]
    subj_score_note = (
        f"主观账评分说明：主观提前介入单独记账（quiz/subjective_trades.csv），与冻结定义前瞻记录"
        f"（forward_record.csv，只记新确认信号）分开，两本账不混；主观笔按约定60日后单独评分，"
        f"本报告不提前评分。以下只计报告日（{date}）及以前的交易，报告日之后的交易不进历史报告；"
        f"同一只股票清仓后重开算新周期，成本/买入日/持仓天数重新起算。截至报告日主观账："
        f"持仓中{len(subj_open)}只"
        f"（{'、'.join(p['name'] + '余' + str(p['remaining']) + '股' for p in subj_open) or '无'}），"
        f"买入记录{sum(p['n_buy'] for p in subj_positions)}笔、"
        f"减仓/卖出记录{sum(p['n_sell'] for p in subj_positions)}笔、"
        f"已清仓周期{sum(p['closed_cycles'] for p in subj_positions)}个。")

    new_today = {k: sum(1 for x in res[k] if x["date"] == date)
                 for k in ("platform_sig", "vcp_sig", "trough_sig")}
    荒 = "今日三形态均无新确认，信号荒。" if not any(new_today.values()) else ""
    index_title = f"中证全指（000985）{idx['close']:.0f}点" if "close" in idx else idx_label
    md = f"""# 盘前报告 {date}（收盘后）· 口径一信号参考

**市场状态一句话：{res['state']}。今日新确认：平台{new_today['platform_sig']}只、VCP{new_today['vcp_sig']}只、trough{new_today['trough_sig']}只。{荒}近15个交易日累计确认：平台{len(res['platform_sig'])}只、VCP{len(res['vcp_sig'])}只、trough{len(res['trough_sig'])}只。**

## 市场状态：{res['state']}
{index_title}，距250日高 {dd_show:.1%}（熊末线-20%，阈值原按自制等权指数标定；等权口径距高{m['dd250']:.1%}、判定{idx.get('state_eq', res['state'])}，{'与中证全指判定一致' if 'close' in idx and idx.get('state_eq') == res['state'] else ('与中证全指判定不同，以中证全指为准' if 'close' in idx else '中证全指不可用')}），站上MA60股票占比 {m['breadth60']:.0%}，今日{idx_label} {ret_show:+.2%}、上涨家数占比 {m['adv']:.0%}。指数在MA20{'上方' if idx.get('above_ma20', m['above_ma20']) else '下方'}、MA60{'上方' if idx.get('above_ma60', m['above_ma60']) else '下方'}。相对强度：全市场 {res['rs']['share_gt_m15']:.0%} 的股票RS距60日高在-15%以内，RS接近新高（>-5%）的 {res['rs']['share_gt_m05']:.0%}。
适用环境：平台/VCP适合强势·震荡，trough适合熊末深跌。

![市场状态](market_state.png)

## 三形态名单（定义与回测一致：前复权、锚点首次突破、回测同款去重）

### trough长底部
近15个交易日新确认{len(res['trough_sig'])}只（20日间隔去重后）。当日信号待下一交易日开盘核验，若开盘不高于失效位，后续名单会剔除。
| 确认日 | 标的 | 确认价 | 现价 | 失效位 | 相对强度 |
|---|---|---:|---:|---:|---|
{sig_rows(res['trough_sig'], 'trough')}
{prob_line('trough')}
形成中（长底部+相对强度过关、差放量站上MA20）共{res['trough_form_n']}只，按距MA20由近到远排序{'全列' if len(t_ranked) <= 8 else '只列最近8只、其余不列'}。触发价为由现价与距MA20推导的MA20参考价（MA20每日移动，确认须收盘站上当日MA20且放量、确认日量比≥1.2；量比列为今日值），失效位为20日低点。三类形成中里trough信息量最高：历史形成中转化约8.2%、埋伏口径约+0.64R（样本内），值得盯放量站上MA20那一下，但没确认前不算信号：
| 标的 | 现价 | 触发价（参考） | 距触发 | 失效位 | 今日量比 | 相对强度 |
|---|---:|---:|---|---:|---:|---|
{form_rows}

### 平台回踩均衡档
近15个交易日新确认{len(res['platform_sig'])}只：
| 确认日 | 标的 | 确认价 | 失效位(pivot) | 宽度 |
|---|---|---:|---:|---:|
{sig_rows(sorted(res['platform_sig'], key=lambda r: r['date']), 'platform')}
{prob_line('platform')}
形成中（首次突破锚点+前置结构过关、未确认）共{res['platform_forming_n']}只，只推距确认价区最近{len(p_top5)}只、其余{res['platform_forming_n']-len(p_top5)}只不列。排序口径：现价到确认价区最近边缘的距离（区内记0，同距按还差条件数少者优先）。确认价区由冻结定义推导：确认收盘宽度（确认价-pivot）/确认价须在3%–6%且低于突破日收盘，即[pivot/0.97, min(pivot/0.94, 突破日收盘))，只是价格条件，量比/TR/ATR门槛见「还差」列，价格到位不等于确认；失效位=pivot，收盘跌回pivot下方此锚点失效。注意：{res['platform_forming_n']}只里{p_empty_n}只名单所列锚点的确认价区为空（突破日收盘距pivot不足约3.1%，价格条件无解、此锚点不可能确认，只能等新突破形成新锚点），价格区非空的只有{res['platform_forming_n']-p_empty_n}只，下表从中取最近{len(p_top5)}只。平台形成中历史转化率约0.22%，基本不会确认，纯观察、别提前动手：
| 标的 | 现价 | 确认价区（参考） | 距触发 | 失效位(pivot) | 还差 | 窗口 |
|---|---:|---:|---|---:|---|---|
{pform_rows}

### VCP严格档
近15个交易日新确认{len(res['vcp_sig'])}只（40日间隔去重后）：
| 触发日 | 标的 | 收盘 | 枢轴 | 收缩低点（结构位） | 收盘×0.925参考 | 收缩深度 |
|---|---|---:|---:|---:|---:|---|
{sig_rows(res['vcp_sig'], 'vcp')}
{VCP_CALIBER_NOTE}
{prob_line('vcp')}
VCP形成中历史转化约26.6%，只作观察；本期扫描未单列VCP形成中名单，VCP形成中的触发价/失效价字段缺（不编造），已确认名单上表已含枢轴与收缩低点（结构位）{('，无新确认就是信号荒' if not res['vcp_sig'] else '')}。

{chr(10).join(f'![图]({fn})' for fn in charts[1:])}

## 主观持仓状态
{subj_section}
{subj_score_note}

## 出场参考（口径一）
- 止损靠失效位，到了无条件出；但名单里那条线与回测止损只对平台/trough是同一条，VCP名单里是收缩低点结构位、回测止损是固定7.5%，两条不互用（见上方VCP段口径标注）。止盈靠15%回撤移动线（回测口径）：保护线=max(止损, 0.85×持仓期最高收盘价)，只上抬不下移，盘中低点触及出场，或者满60个交易日出场，哪个先到算哪个。不要锁成本、不要均线出场、不要更紧的回撤档，这些都测过有害（trailing_stop_report.md）。
- {TRAILING_CALIBER_NOTE}
- 20日时间检查（影子候选，未写进冻结定义）：买入后20个交易日最高涨幅仍不到+5%，trough强提示考虑腾名额（死钱该走）；VCP弱提示、结合主观判断；平台可豁免（慢热大涨是它的利润来源，20日没动静不代表失败）。口径二账户层测得年化+10.2%→+11.6%、2017后+8.1%→+11.4%，但增益靠腾名额周转、集中在2024年后信号密集期，信号荒年代没用，要打折读。

## 风险提示
- 信号参考，不是账户收益，也不是投资建议。全部数字为样本内迭代上限：定义在2009–2026同一批数据上挑选（多重比较降级仍成立），引用时连带2017后值与摩擦后值。幸存者偏差已补347只退市股+现ST192只重跑定死，实测近零（平台+0.90→+0.86R、VCP+0.47/+0.55→+0.55/+0.65R、trough+0.69→+0.69R），连亏按扩池读（平台25、trough36）。
- trough止损宽、信号扎堆，仓位按宽止损和连亏定；不接飞刀，只做放量站上MA20确认后的。
- 平台胜率约三成、靠大赢家，单笔别重注；形成中名单为启发式，确认率未测。
- 数据覆盖：股票池{cov['pool']}只，加载{cov['loaded']}只，{cov['to_cut']}只更新到{date}收盘；增量更新时同步刷新复权因子并由未复权价重算前复权，除权日无拼接跳空。更新失败{len(cov['update']['fail'])}只。
"""
    open(os.path.join(OUT, "report.md"), "w").write(md)

    def img(fn):
        b = base64.b64encode(open(os.path.join(OUT, fn), "rb").read()).decode()
        return f'<img src="data:image/png;base64,{b}" style="max-width:100%">'
    body = md
    for fn in charts:
        body = body.replace(f"![市场状态]({fn})", img(fn)).replace(f"![图]({fn})", img(fn))
    lines, out_html, in_table = body.split("\n"), [], False
    for ln in lines:
        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            if not in_table:
                out_html.append('<table border="1" cellspacing="0" cellpadding="4" style="border-collapse:collapse;font-size:14px">')
                in_table = True
            out_html.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out_html.append("</table>"); in_table = False
        if ln.startswith("# "):
            out_html.append(f"<h1>{html.escape(ln[2:])}</h1>")
        elif ln.startswith("## "):
            out_html.append(f"<h2>{html.escape(ln[3:])}</h2>")
        elif ln.startswith("### "):
            out_html.append(f"<h3>{html.escape(ln[4:])}</h3>")
        elif ln.startswith("<img"):
            out_html.append(ln)
        elif ln.strip():
            out_html.append(f"<p>{html.escape(ln).replace('**', '')}</p>")
    if in_table:
        out_html.append("</table>")
    doc = ('<html><head><meta charset="utf-8"></head>'
           '<body style="font-family:sans-serif;max-width:900px;margin:auto;line-height:1.6">'
           + "\n".join(out_html) + "</body></html>")
    open(os.path.join(OUT, "report.html"), "w").write(doc)
    print("done", date, charts, len(doc))
    print(prob_line("platform")); print(prob_line("vcp")); print(prob_line("trough"))


if __name__ == "__main__":
    main()
