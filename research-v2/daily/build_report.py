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
Usage: build_report.py [YYYY-MM-DD] [out_dir]  (default: latest daily dir;
out_dir overrides where report/charts are written, inputs still read from
daily/<date>, so a sample run need not overwrite the historical report)"""
import os, sys, json, base64, html, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signals as S

BASE = S.BASE
date = sys.argv[1] if len(sys.argv) > 1 else sorted(
    os.path.basename(d) for d in glob.glob(os.path.join(BASE, "daily", "20*")))[-1]
IN = os.path.join(BASE, "daily", date)
OUT = sys.argv[2] if len(sys.argv) > 2 else IN
os.makedirs(OUT, exist_ok=True)
res = json.load(open(os.path.join(IN, "scan_result.json")))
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
        d = c / hi - 1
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
detail = pd.read_csv(os.path.join(BASE, "signal_reference_v2_detail.csv"), parse_dates=["date"])
execs = pd.read_csv(os.path.join(BASE, "executable_signals.csv"), parse_dates=["signal_date"])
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
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig(os.path.join(OUT, "market_state.png"), dpi=130); plt.close()

# ---- K-line charts from qfq data (same caliber as signals) ----
def kchart(sym, title, lines, fn):
    raw, fac = S.load_raw(os.path.join(S.DATA, sym + ".pkl"))
    df = S.qfq_df(raw, fac, 200)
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
# Ledger is a transaction log (买入/减仓/卖出); aggregate to current positions
# so a reduction row is never misread as a second holding.
def load_subjective_positions():
    path = os.path.join(BASE, "quiz", "subjective_trades.csv")
    if not os.path.exists(path):
        return []
    tx = pd.read_csv(path, dtype={"代码": str})
    positions = {}
    for _, t in tx.iterrows():
        code = str(t["代码"]).zfill(6)
        pos = positions.setdefault(code, dict(code=code, name=t["名称"], buys=[],
                                              buy_dates=[], n_buy=0, n_sell=0,
                                              realized=0.0, remaining=0, stop=None,
                                              first_date=t["日期"], form=t.get("形态状态", ""),
                                              txns=[]))
        action = str(t.get("动作", "买入"))
        price = float(t["成交价"]) if "成交价" in tx.columns else float(t["买入价"])
        shares = int(t["股数"])
        pos["txns"].append(f"{t['日期']}{action}{shares}股@{price:.2f}")
        if action == "买入":
            pos["buys"].append((price, shares))
            pos["buy_dates"].append(str(t["日期"]))
            pos["n_buy"] += 1
        else:
            pos["n_sell"] += 1
        realized = t.get("已实现盈亏元")
        if pd.notna(realized) and str(realized) != "":
            pos["realized"] += float(realized)
        if "剩余股数" in tx.columns and pd.notna(t["剩余股数"]):
            pos["remaining"] = int(t["剩余股数"])
        elif action == "买入":
            pos["remaining"] += shares
        else:
            pos["remaining"] -= shares
        if pd.notna(t.get("止损")) and str(t.get("止损")) != "":
            pos["stop"] = float(t["止损"])
    out = []
    for pos in positions.values():
        bought = sum(sh for _, sh in pos["buys"])
        pos["cost"] = sum(pr * sh for pr, sh in pos["buys"]) / bought if bought else None
        out.append(pos)
    return out

subj_positions = load_subjective_positions()
for pos in subj_positions:
    if pos["remaining"] <= 0:
        continue
    code = pos["code"]
    sym = next((p + code for p in ("sh", "sz", "bj")
                if os.path.exists(os.path.join(S.DATA, p + code + ".pkl"))), None)
    fn = f"kline_{sym}.png" if sym else None
    if sym and fn not in charts:
        form = next((x for x in res["platform_forming"] if x["sym"] == sym), None)
        lines = [(pos["cost"], f"成本{pos['cost']:.2f} 余{pos['remaining']}股", "blue")]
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
            out.append(f"| {x['date'][5:]} | {x['sym'][2:]} {x['name']} | {x['close']:.2f} | {x['pivot']:.2f} | {x['stop']:.2f} | {x['depths']} |")
    return "\n".join(out) if out else "| - | 无 | - | - | - | - |"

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
    cand = [os.path.join(S.DATA, p + code + ".pkl") for p in ("sh", "sz", "bj")]
    path = next((p for p in cand if os.path.exists(p)), None)
    close_now, bars = None, None
    if path:
        raw, fac = S.load_raw(path)
        bars = S.qfq_df(raw, fac, 200)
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
    realized_text = f"已实现盈亏约{pos['realized']:+.0f}元（未计费用）；" if pos["realized"] else ""
    stop_text = (f"止损{stop:.2f}" if stop is not None else "止损未告知（不臆测）")
    if shares <= 0:
        subj_lines.append(f"- {code} {pos['name']}：{txn_text}，已清仓。{realized_text}"
                          f"主观交易单独记账，不进冻结定义前瞻记录。")
        continue
    if close_now is None:
        subj_lines.append(f"- {code} {pos['name']}：{txn_text}，现余{shares}股，成本{cost:.2f}，"
                          f"{stop_text}。{realized_text}最新收盘价未取到，确认状态：{status}。")
        continue
    pnl = (close_now - cost) * shares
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
    buy_dt = pd.Timestamp(min(pos["buy_dates"])) if pos["buy_dates"] else None
    if buy_dt is None or bars is None:
        checkpoint = "20日检查点：买入日期缺，无法推算"
        trailing = "15%移动线：待跟踪（无买入后行情数据）"
    else:
        after = bars[bars.date > buy_dt]
        elapsed = len(after)
        if elapsed >= 20:
            cp_date = after.date.iloc[19]
            hi20 = float(after.high.iloc[:20].max())
            checkpoint = (f"20日检查点{cp_date.date()}已到（买入后第20个交易日），"
                          f"20日内最高涨幅{hi20/cost-1:+.1%}（前复权最高价{hi20:.2f}对成本）")
        else:
            base = max(report_dt, buy_dt)
            est = np.busday_offset(base.date(), 20 - elapsed, roll="forward")
            checkpoint = (f"20日检查点约{est}（买入日记第0日、其后第20个交易日；"
                          f"已过{elapsed}个交易日、还剩{20-elapsed}个，日期按工作日推算未扣节假日）")
        since = bars[bars.date >= buy_dt]
        if not len(since):
            trailing = "15%移动线：待跟踪（买入后尚无行情数据入账，不编造高点）"
        else:
            hi = float(since.high.max())
            line = hi * 0.85
            if hi <= cost:
                trailing = (f"15%移动线：买入以来最高{hi:.2f}（含买入日、前复权）未超成本，"
                            f"移动线参考{line:.2f}暂不生效，以止损为准")
            elif stop is not None and line <= stop:
                trailing = (f"15%移动线：买入以来最高{hi:.2f}，移动线{line:.2f}低于止损{stop:.2f}，"
                            f"暂以止损为准")
            else:
                trailing = (f"15%移动线：买入以来最高{hi:.2f}，移动线{line:.2f}"
                            f"（现价距线{close_now/line-1:+.1%}）")
                if close_now <= line:
                    alerts.append("【⚠已破15%移动线】")
    future_buy = "（买入日晚于本报告数据日，现价为报告日收盘、仅供对照）" if buy_dt is not None and buy_dt > report_dt else ""
    subj_lines.append(
        f"- {''.join(alerts)}{code} {pos['name']}：{txn_text}，现余{shares}股，成本{cost:.2f}，{stop_text}。"
        f"{realized_text}最新收盘{close_now:.2f}{future_buy}，距成本{close_now/cost-1:+.2%}"
        f"（浮动盈亏约{pnl:+.0f}元，未计费用）；{dist_stop}；{dist_pivot}；{checkpoint}；{trailing}。"
        f"确认状态：{status}。入场时记录的形态状态：{pos['form']}。"
        f"形成中名单每股只留最接近确认的一个锚点，锚点与入场记录不同不代表已确认。"
        f"只报状态，不下买卖指令；主观交易单独记账，不进冻结定义前瞻记录。")
subj_section = "\n".join(subj_lines) if subj_lines else "- 无已告知的主观持仓。"
subj_open = [p for p in subj_positions if p["remaining"] > 0]
subj_score_note = (
    f"主观账评分说明：主观提前介入单独记账（quiz/subjective_trades.csv），与冻结定义前瞻记录"
    f"（forward_record.csv，只记新确认信号）分开，两本账不混；主观笔按约定60日后单独评分，"
    f"本报告不提前评分。当前主观账：持仓中{len(subj_open)}只"
    f"（{'、'.join(p['name'] + '余' + str(p['remaining']) + '股' for p in subj_open) or '无'}），"
    f"买入记录{sum(p['n_buy'] for p in subj_positions)}笔、"
    f"减仓/卖出记录{sum(p['n_sell'] for p in subj_positions)}笔、"
    f"已清仓{sum(1 for p in subj_positions if p['remaining'] <= 0)}只。")

new_today = {k: sum(1 for x in res[k] if x["date"] == date)
             for k in ("platform_sig", "vcp_sig", "trough_sig")}
荒 = "今日三形态均无新确认，信号荒。" if not any(new_today.values()) else ""
md = f"""# 盘前报告 {date}（收盘后）· 口径一信号参考

**市场状态一句话：{res['state']}。今日新确认：平台{new_today['platform_sig']}只、VCP{new_today['vcp_sig']}只、trough{new_today['trough_sig']}只。{荒}近15个交易日累计确认：平台{len(res['platform_sig'])}只、VCP{len(res['vcp_sig'])}只、trough{len(res['trough_sig'])}只。**

## 市场状态：{res['state']}
中证全指（000985）{idx.get('close', float('nan')):.0f}点，距250日高 {dd_show:.1%}（熊末线-20%，阈值原按自制等权指数标定；等权口径距高{m['dd250']:.1%}、判定{idx.get('state_eq', res['state'])}，{'与中证全指判定一致' if idx.get('state_eq') == res['state'] else '与中证全指判定不同，以中证全指为准'}），站上MA60股票占比 {m['breadth60']:.0%}，今日中证全指 {ret_show:+.2%}、上涨家数占比 {m['adv']:.0%}。指数在MA20{'上方' if idx.get('above_ma20', m['above_ma20']) else '下方'}、MA60{'上方' if idx.get('above_ma60', m['above_ma60']) else '下方'}。相对强度：全市场 {res['rs']['share_gt_m15']:.0%} 的股票RS距60日高在-15%以内，RS接近新高（>-5%）的 {res['rs']['share_gt_m05']:.0%}。
适用环境：平台/VCP适合强势·震荡，trough适合熊末深跌。

![市场状态](market_state.png)

## 三形态名单（定义与回测一致：前复权、锚点首次突破、回测同款去重）

### trough长底部
近15个交易日新确认{len(res['trough_sig'])}只（20日间隔去重后）：
| 确认日 | 标的 | 确认价 | 现价 | 失效位 | 相对强度 |
|---|---|---:|---:|---:|---|
{sig_rows(res['trough_sig'][-15:], 'trough')}
{prob_line('trough')}
形成中（长底部+相对强度过关、差放量站上MA20）共{res['trough_form_n']}只，按距MA20由近到远排序{'全列' if len(t_ranked) <= 8 else '只列最近8只、其余不列'}。触发价为由现价与距MA20推导的MA20参考价（MA20每日移动，确认须收盘站上当日MA20且放量、确认日量比≥1.2；量比列为今日值），失效位为20日低点。三类形成中里trough信息量最高：历史形成中转化约8.2%、埋伏口径约+0.64R（样本内），值得盯放量站上MA20那一下，但没确认前不算信号：
| 标的 | 现价 | 触发价（参考） | 距触发 | 失效位 | 今日量比 | 相对强度 |
|---|---:|---:|---|---:|---:|---|
{form_rows}

### 平台回踩均衡档
近15个交易日新确认{len(res['platform_sig'])}只：
| 确认日 | 标的 | 确认价 | 失效位(pivot) | 宽度 |
|---|---|---:|---:|---:|
{sig_rows(res['platform_sig'], 'platform')}
{prob_line('platform')}
形成中（首次突破锚点+前置结构过关、未确认）共{res['platform_forming_n']}只，只推距确认价区最近{len(p_top5)}只、其余{res['platform_forming_n']-len(p_top5)}只不列。排序口径：现价到确认价区最近边缘的距离（区内记0，同距按还差条件数少者优先）。确认价区由冻结定义推导：确认收盘宽度（确认价-pivot）/确认价须在3%–6%且低于突破日收盘，即[pivot/0.97, min(pivot/0.94, 突破日收盘))，只是价格条件，量比/TR/ATR门槛见「还差」列，价格到位不等于确认；失效位=pivot，收盘跌回pivot下方此锚点失效。注意：{res['platform_forming_n']}只里{p_empty_n}只名单所列锚点的确认价区为空（突破日收盘距pivot不足约3.1%，价格条件无解、此锚点不可能确认，只能等新突破形成新锚点），价格区非空的只有{res['platform_forming_n']-p_empty_n}只，下表从中取最近{len(p_top5)}只。平台形成中历史转化率约0.22%，基本不会确认，纯观察、别提前动手：
| 标的 | 现价 | 确认价区（参考） | 距触发 | 失效位(pivot) | 还差 | 窗口 |
|---|---:|---:|---|---:|---|---|
{pform_rows}

### VCP严格档
近15个交易日新确认{len(res['vcp_sig'])}只（40日间隔去重后）：
| 触发日 | 标的 | 收盘 | 枢轴 | 收缩低点止损 | 收缩深度 |
|---|---|---:|---:|---:|---|
{sig_rows(res['vcp_sig'], 'vcp')}
{prob_line('vcp')}
VCP形成中历史转化约26.6%，只作观察；本期扫描未单列VCP形成中名单，VCP形成中的触发价/失效价字段缺（不编造），已确认名单上表已含枢轴与收缩低点止损{('，无新确认就是信号荒' if not res['vcp_sig'] else '')}。

{chr(10).join(f'![图]({fn})' for fn in charts[1:])}

## 主观持仓状态
{subj_section}
{subj_score_note}

## 出场参考（口径一）
- 止损靠失效位（名单里那条线），到了无条件出；止盈靠15%回撤移动线：买入后保护线只上抬不下移，从最高价回撤15%出场，或者满60个交易日出场，哪个先到算哪个。不要锁成本、不要均线出场、不要更紧的回撤档，这些都测过有害（trailing_stop_report.md）。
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
