#!/usr/bin/env python3
"""Build pre-market report (md + html + charts) from scan_result.json.
Probability references always carry: full-period, 2017+, and friction-net
values, with sample-in-iteration caveats (audit 2026-12-18; survivorship
rerun same day measured near-zero). Exit guidance section added 2026-12-18
evening per trailing-stop study: 15% trailing / 60d / invalidation, plus
20-day time check as shadow candidate (not part of frozen definition).
Usage: build_report.py [YYYY-MM-DD]  (default: latest daily dir)"""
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
OUT = os.path.join(BASE, "daily", date)
res = json.load(open(os.path.join(OUT, "scan_result.json")))
mkt = pd.read_csv(os.path.join(OUT, "market.csv"), parse_dates=["date"]).tail(250)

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
csi_path = os.path.join(OUT, "index_csi000985.csv")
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
if res["platform_forming"]:
    f = res["platform_forming"][0]
    charts.append(kchart(f["sym"],
        f"{f['sym'][2:]} {f['name']}  平台形成中（未确认，启发式）现价{f['close']:.2f}  还差：{f['missing']}",
        [(f["P"], f"pivot/失效位 P={f['P']:.2f}", "purple"),
         (f["close_t0"], f"突破日收盘{f['close_t0']:.2f}", "blue")],
        f"kline_{f['sym']}.png"))
if res["trough_form"]:
    f = res["trough_form"][0]
    charts.append(kchart(f["sym"],
        f"{f['sym'][2:]} {f['name']}  trough形成中（未确认，启发式）现价{f['close']:.2f}  距MA20 {f['gap_ma20']:.1%}，等放量站上MA20确认",
        [(f["stop"], f"失效位(20日低点)={f['stop']:.2f}", "purple")],
        f"kline_{f['sym']}.png"))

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

form_rows = "\n".join(
    f"| {x['sym'][2:]} {x['name']} | {x['close']:.2f} | 距MA20 {x['gap_ma20']:.1%} | {x['stop']:.2f} | RS距高{x['rs_dd60']:.0%} |"
    for x in res["trough_form"][:8]) or "| - | 无 | - | - | - |"
pform_rows = "\n".join(
    f"| {x['sym'][2:]} {x['name']} | {x['t0_date'][5:]} | {x['close']:.2f} | {x['P']:.2f} | {x['missing']} | 窗口剩{x['days_left']}日 |"
    for x in res["platform_forming"][:10]) or "| - | 无 | - | - | - | - |"

md = f"""# 盘前报告 {date}（收盘后）· 口径一信号参考

**市场状态：{res['state']}。近15个交易日新确认：平台{len(res['platform_sig'])}只、VCP{len(res['vcp_sig'])}只、trough{len(res['trough_sig'])}只。**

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
形成中（长底部+相对强度过关、差放量站上MA20；启发式，确认率未测）共{res['trough_form_n']}只，前8：
| 标的 | 现价 | 距MA20 | 失效位 | 相对强度 |
|---|---:|---:|---:|---|
{form_rows}

### 平台回踩均衡档
近15个交易日新确认{len(res['platform_sig'])}只：
| 确认日 | 标的 | 确认价 | 失效位(pivot) | 宽度 |
|---|---|---:|---:|---:|
{sig_rows(res['platform_sig'], 'platform')}
{prob_line('platform')}
形成中（首次突破锚点+前置结构过关、未确认；启发式，确认率未测）共{res['platform_forming_n']}只，前10：
| 标的 | 突破日 | 现价 | pivot | 还差 | 窗口 |
|---|---|---:|---:|---|---|
{pform_rows}

### VCP严格档
近15个交易日新确认{len(res['vcp_sig'])}只（40日间隔去重后）：
| 触发日 | 标的 | 收盘 | 枢轴 | 收缩低点止损 | 收缩深度 |
|---|---|---:|---:|---:|---|
{sig_rows(res['vcp_sig'], 'vcp')}
{prob_line('vcp')}

{chr(10).join(f'![图]({fn})' for fn in charts[1:])}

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
