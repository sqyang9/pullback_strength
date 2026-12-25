#!/usr/bin/env python3
"""口径二（全定量双引擎）每日盘后执行脚本。

只读复用 research-v2/local_runs/<cut>_*/ 的产出（market.csv + scan_result.json）与 kdata ETF 行情，
绝不改动任何口径一冻结文件。

输出：
  1. systematic_k2/ledger/k2_daily_signals.csv  （append-only，带引擎 SHA256 哈希）
  2. systematic_k2/ledger/k2_paper_nav.csv      （append-only，逐日零未来函数实盘纸面净值 vs 沪深300/中证500/中证1000）
  3. systematic_k2/reports/k2_order_<cut>.md    （明日开盘执行单 Markdown）
  4. systematic_k2/reports/k2_order_<cut>.html  （明日开盘执行单 HTML，可直接浏览器打开）

用法：
  python -X utf8 -B systematic_k2/run_k2_daily.py [--capital 300000] [--etf-share 0.5] [--run <run_dir>]
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import k2_engine as K2  # noqa: E402


def render_markdown(ctx: dict) -> str:
    cut = ctx["cut"]
    m = ctx["macro"]
    cap_tot = ctx["capital"]
    etf_cap = ctx["etf_capital"]
    stk_cap = ctx["stock_capital"]
    etf_orders = ctx["etf_orders"]
    nonc_orders = ctx["nonc_orders"]
    stk_cands = ctx["stock_candidates"]
    open_pos = ctx["open_positions"]
    nav_rows = ctx["paper_nav_rows"]

    w_core = m["w_core"]
    w_nonc = m["w_nonc"]
    etf_used = sum(o["est_amt"] for o in etf_orders)
    etf_cash = max(0.0, etf_cap - etf_used)
    n_exec = sum(1 for s in stk_cands if s["action"] == "可开仓")

    headline = (
        f"截止日 **{cut}** | 全A宽度 `breadth60={m['breadth60']:.3f}` "
        f"(MA5={m['b_ma5']:.3f} / MA10={m['b_ma10']:.3f} / MA20={m['b_ma20']:.3f}, 20日涨跌={m['r20']*100:+.2f}%, 环境档={m['env_tier']}) | "
        f"**ETF核心目标仓位 `{w_core*100:.1f}%`**（影子非C `{w_nonc*100:.0f}%`）| "
        f"**三形态个股新信号 `{len(stk_cands)}` 只（通过行业去重可开仓 `{n_exec}` 只）**"
    )

    lines = [
        f"# 口径二 · 明日开盘执行单（截止 {cut}）",
        "",
        f"> {headline}",
        "",
        f"- 总资金口径：**¥{cap_tot:,.0f}**（ETF核心仓 `¥{etf_cap:,.0f}` [{ctx['etf_share']*100:.0f}%] + 三形态个股卫星仓 `¥{stk_cap:,.0f}` [{(1-ctx['etf_share'])*100:.0f}%]）",
        f"- 引擎版本：`{K2.ENGINE_VERSION}` | 规则哈希：`{ctx['engine_hash'][:16]}...` | 账本写入：`signals={ctx['sig_status']}`、`paper_nav={ctx['nav_status']}`",
        "",
        "---",
        "",
        "## 一、Engine 1 · ETF 核心仓（明日开盘调仓指令）",
        "",
        f"主信号 **Core-Smooth（零空洞三周期宽度扩张）**：`s5={int(m['s5'])}`, `s10={int(m['s10'])}`, `s20={int(m['s20'])}` → 目标权益仓位 **`{w_core*100:.1f}%`**（四档：`0% / 33.3% / 66.7% / 100%`）。",
        "",
        "| 标的 | 名称 | 核心仓权重 | 参考昨收 | 目标金额(元) | 建议目标股数(100股整数倍) | 预计市值(元) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for o in etf_orders:
        px_s = f"{o['ref_close']:.3f}" if o["ref_close"] is not None else "N/A"
        lines.append(
            f"| `{o['code']}` | {o['name']} | {o['sleeve_weight_pct']:.1f}% | {px_s} | "
            f"{o['target_amt']:,.0f} | **{o['target_shares']:,}** | {o['est_amt']:,.0f} |"
        )
    lines.append(
        f"| `511880` | 闲置现金/货币ETF/逆回购 | {(1.0 - w_core)*100:.1f}% | — | "
        f"{etf_cash:,.0f} | 按剩余资金配置 | {etf_cash:,.0f} |"
    )

    lines += [
        "",
        f"> **影子对照（Core-NonC 低仓狙击版）**：当前环境 `{m['env_tier']}` → 目标仓位 **`{w_nonc*100:.0f}%`**"
        + ("（510500/512100 各半仓：" + "，".join(f"{o['code']} {o['target_shares']:,}股" for o in nonc_orders) + "）" if w_nonc > 0 else "（空仓守现金/货币ETF）")
        + "。该规则仅作并行纸面净值对照，实盘主仓以零空洞 Core-Smooth 为准。",
        "",
        "### 最近 10 个交易日宽度轨迹（确认无毛刺）",
        "",
        "| 日期 | 全A涨跌 | breadth60 | MA5 | MA10 | MA20 | 20日涨跌 | 环境档 | Core-Smooth | Shadow-NonC |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|",
    ]
    for r in ctx["recent_macro"]:
        lines.append(
            f"| {r['date']} | {r['ret']*100:+.2f}% | {r['breadth60']:.3f} | {r['b_ma5']:.3f} | "
            f"{r['b_ma10']:.3f} | {r['b_ma20']:.3f} | {r['r20']*100:+.2f}% | {r['env_tier']} | "
            f"**{r['w_core']*100:.1f}%** | {r['w_nonc']*100:.0f}% |"
        )

    lines += [
        "",
        "---",
        "",
        f"## 二、Engine 2 · 三形态个股卫星仓（冻结信号 + 持仓同行业限 1 只）",
        "",
        f"当前已登记卫星持仓：**{len(open_pos)} / 5 只**（持仓台账：`systematic_k2/ledger/k2_stock_positions.csv`）。",
        "",
    ]
    if not stk_cands:
        lines.append("今日冻结三形态（平台均衡 / VCP严格 / trough长底部）**无新确认信号**；卫星仓仅按既有持仓的止损/15%移动止盈线巡检。")
    else:
        lines += [
            "| 代码 | 名称 | 形态 | 行业 | 参考收 | 止损位 | 宽度 | 动作 | 原因/口径 | 建议股数 | 预计金额 |",
            "|---|---|---|---|---:|---:|---:|---|---|---:|---:|",
        ]
        for s in stk_cands:
            px_s = f"{s['ref_close']:.2f}" if s["ref_close"] is not None else "N/A"
            st_s = f"{s['stop_price']:.2f}" if s["stop_price"] is not None else "N/A"
            wd_s = f"{s['width_pct']:.1f}%" if s["width_pct"] is not None else "N/A"
            note = s["reason"] if s["reason"] else s["stop_note"]
            lines.append(
                f"| `{s['sym']}` | {s['name']} | {s['form']} | {s['sector_name']} | {px_s} | {st_s} | {wd_s} | "
                f"**{s['action']}** | {note} | {s['est_shares']:,} | {s['est_amt']:,.0f} |"
            )
    lines += [
        "",
        "> **次日开盘核验铁律**：开盘一字涨停或开盘价 ≤ 止损位一律放弃；实际成交股数须按**明日开盘价**重算 `floor(卫星净值×1% / (开盘价 - 止损价) / 100) × 100`；VCP 卫星仓按固定 7.5% 止损（与回测口径一致）。",
        "",
        "---",
        "",
        "## 三、前瞻纸面净值跟踪（零未来函数自动结算）",
        "",
    ]
    if nav_rows:
        last_n = nav_rows[-1]
        lines += [
            f"已累计前瞻交易日：**{len(nav_rows)} 天**（起点 `{nav_rows[0]['date']}` = 1.0000，最新结算 `{last_n['date']}`）：",
            "",
            "| 组合 / 基准 | 最新净值 | 累计收益 | 今日执行仓位 |",
            "|---|---:|---:|---:|",
            f"| **口径二 ETF核心 (Core-Smooth 510500+512100)** | {float(last_n['nav_core_etf']):.4f} | {(float(last_n['nav_core_etf'])-1)*100:+.2f}% | {float(last_n['w_core_exec'])*100:.1f}% |",
            f"| 影子对照 ETF (Core-NonC 510500+512100) | {float(last_n['nav_nonc_etf']):.4f} | {(float(last_n['nav_nonc_etf'])-1)*100:+.2f}% | {float(last_n['w_nonc_exec'])*100:.0f}% |",
            f"| 基准：沪深300ETF (510300) 买入持有 | {float(last_n['nav_bh_510300']):.4f} | {(float(last_n['nav_bh_510300'])-1)*100:+.2f}% | 100.0% |",
            f"| 基准：中证500ETF (510500) 买入持有 | {float(last_n['nav_bh_510500']):.4f} | {(float(last_n['nav_bh_510500'])-1)*100:+.2f}% | 100.0% |",
            f"| 基准：中证1000ETF (512100) 买入持有 | {float(last_n['nav_bh_512100']):.4f} | {(float(last_n['nav_bh_512100'])-1)*100:+.2f}% | 100.0% |",
        ]
    else:
        lines.append("纸面净值尚未初始化。")

    lines += [
        "",
        "---",
        "",
        "## 四、历史严格样本外参考锚与前瞻验收纪律",
        "",
        "| 组合（真实 510500+512100 ETF + 冻结三形态S1行业限1） | 2017–2026 年化 | 最大回撤 | 夏普 | 2021–2026 年化 / 夏普 | 均仓 |",
        "|---|---:|---:|---:|---:|---:|",
        "| 纯ETF · Core-Smooth（0.1%费，0%现金） | +7.62% | -22.96% | 0.58 | +9.70% / 0.72 | 55.0% |",
        "| **50/50双引擎 · Core-Smooth + S1（0%现金）** | **+8.16%** | **-20.02%** | **0.72** | **+10.58% / 0.91** | 47.4% |",
        "| 50/50双引擎 · Core-Smooth + S1（悲观双倍摩擦） | +6.03% | -22.14% | 0.55 | +8.42% / 0.74 | 47.4% |",
        "| **50/50双引擎 · Core-Smooth + S1（含2%货基）** | **+9.28%** | **-19.46%** | **0.81** | **+11.74% / 1.00** | 47.4% |",
        "| 影子 50/50 · Core-NonC + S1（0%现金） | +7.62% | -15.90% | 0.79 | +8.67% / 0.90 | 28.4% |",
        "| 基准：510300 / 510500 / 512100 买入持有 | +1.60% / -0.38% / -0.68% | -45%～-48% | 0.10～0.18 | -4.8%～-1.4% | 100% |",
        "",
        "**前瞻验收红线（中途严禁改参）**：",
        "1. 纸面/小仓前瞻运行满 120 个交易日（约半年）或经历 1 次完整宽度扩张→回落波次；",
        "2. ETF 核心仓须在回撤小于等权 510500+512100 买入持有的前提下实现正超额，且实盘单边滑点不超 0.10%；",
        "3. 三形态卫星仓须结合四组前瞻账（原始/可执行/选中/放弃）满 50 笔后独立复核，决定维持 50/50 还是升纯 ETF 仓位比例。",
    ]
    return "\n".join(lines) + "\n"


def render_html(md_text: str, ctx: dict) -> str:
    """Clean, self-contained HTML order card (zero external assets)."""
    m = ctx["macro"]
    cut = ctx["cut"]
    w_core = m["w_core"]
    w_nonc = m["w_nonc"]
    badge_bg = "#16a34a" if w_core >= 0.66 else ("#d97706" if w_core > 0 else "#475569")
    badge_txt = f"ETF 核心目标仓位 {w_core*100:.1f}%"
    nonc_badge = f"影子非C {w_nonc*100:.0f}% ({m['env_tier']})"

    etf_rows_html = []
    etf_used = sum(o["est_amt"] for o in ctx["etf_orders"])
    etf_cash = max(0.0, ctx["etf_capital"] - etf_used)
    for o in ctx["etf_orders"]:
        px = f"{o['ref_close']:.3f}" if o["ref_close"] is not None else "N/A"
        etf_rows_html.append(
            f"<tr><td><code>{o['code']}</code></td><td>{html.escape(o['name'])}</td>"
            f"<td class='num'>{o['sleeve_weight_pct']:.1f}%</td><td class='num'>{px}</td>"
            f"<td class='num'>¥{o['target_amt']:,.0f}</td><td class='num strong'>{o['target_shares']:,} 股</td>"
            f"<td class='num'>¥{o['est_amt']:,.0f}</td></tr>"
        )
    etf_rows_html.append(
        f"<tr class='muted'><td><code>511880</code></td><td>闲置现金 / 货币ETF / 逆回购</td>"
        f"<td class='num'>{(1-w_core)*100:.1f}%</td><td class='num'>—</td>"
        f"<td class='num'>¥{etf_cash:,.0f}</td><td class='num'>按余额配置</td>"
        f"<td class='num'>¥{etf_cash:,.0f}</td></tr>"
    )

    if not ctx["stock_candidates"]:
        stk_html = "<p class='empty'>今日冻结三形态（平台均衡 / VCP严格 / trough长底部）无新确认信号，卫星仓仅按既有持仓保护线巡检。</p>"
    else:
        srows = []
        for s in ctx["stock_candidates"]:
            cls = "ok" if s["action"] == "可开仓" else "skip"
            px = f"{s['ref_close']:.2f}" if s["ref_close"] is not None else "N/A"
            st = f"{s['stop_price']:.2f}" if s["stop_price"] is not None else "N/A"
            wd = f"{s['width_pct']:.1f}%" if s["width_pct"] is not None else "N/A"
            note = s["reason"] if s["reason"] else s["stop_note"]
            srows.append(
                f"<tr><td><code>{html.escape(s['sym'])}</code></td><td>{html.escape(s['name'])}</td>"
                f"<td>{html.escape(s['form'])}</td><td>{html.escape(s['sector_name'])}</td>"
                f"<td class='num'>{px}</td><td class='num'>{st}</td><td class='num'>{wd}</td>"
                f"<td><span class='pill {cls}'>{html.escape(s['action'])}</span></td>"
                f"<td>{html.escape(note)}</td><td class='num strong'>{s['est_shares']:,}</td>"
                f"<td class='num'>¥{s['est_amt']:,.0f}</td></tr>"
            )
        stk_html = (
            "<table><thead><tr><th>代码</th><th>名称</th><th>形态</th><th>行业</th>"
            "<th class='num'>参考收</th><th class='num'>止损位</th><th class='num'>宽度</th>"
            "<th>动作</th><th>原因/口径</th><th class='num'>建议股数</th><th class='num'>预计金额</th></tr></thead>"
            "<tbody>" + "".join(srows) + "</tbody></table>"
        )

    macro_rows = []
    for r in ctx["recent_macro"]:
        macro_rows.append(
            f"<tr><td>{r['date']}</td><td class='num'>{r['ret']*100:+.2f}%</td>"
            f"<td class='num strong'>{r['breadth60']:.3f}</td><td class='num'>{r['b_ma5']:.3f}</td>"
            f"<td class='num'>{r['b_ma10']:.3f}</td><td class='num'>{r['b_ma20']:.3f}</td>"
            f"<td class='num'>{r['r20']*100:+.2f}%</td><td class='num'>{r['env_tier']}</td>"
            f"<td class='num strong'>{r['w_core']*100:.1f}%</td><td class='num'>{r['w_nonc']*100:.0f}%</td></tr>"
        )

    nav_html = ""
    if ctx["paper_nav_rows"]:
        ln = ctx["paper_nav_rows"][-1]
        nav_html = f"""
        <div class="card">
          <h2>三、前瞻纸面净值（已跟踪 {len(ctx['paper_nav_rows'])} 日，起点 {ctx['paper_nav_rows'][0]['date']} = 1.0000）</h2>
          <table><thead><tr><th>策略 / 基准</th><th class='num'>最新净值</th><th class='num'>累计收益</th><th class='num'>当前执行仓位</th></tr></thead>
          <tbody>
            <tr><td class='strong'>口径二 ETF核心 (Core-Smooth 510500+512100)</td><td class='num strong'>{float(ln['nav_core_etf']):.4f}</td><td class='num'>{(float(ln['nav_core_etf'])-1)*100:+.2f}%</td><td class='num'>{float(ln['w_core_exec'])*100:.1f}%</td></tr>
            <tr><td>影子对照 ETF (Core-NonC 510500+512100)</td><td class='num'>{float(ln['nav_nonc_etf']):.4f}</td><td class='num'>{(float(ln['nav_nonc_etf'])-1)*100:+.2f}%</td><td class='num'>{float(ln['w_nonc_exec'])*100:.0f}%</td></tr>
            <tr class='muted'><td>基准：沪深300ETF (510300)</td><td class='num'>{float(ln['nav_bh_510300']):.4f}</td><td class='num'>{(float(ln['nav_bh_510300'])-1)*100:+.2f}%</td><td class='num'>100.0%</td></tr>
            <tr class='muted'><td>基准：中证500ETF (510500)</td><td class='num'>{float(ln['nav_bh_510500']):.4f}</td><td class='num'>{(float(ln['nav_bh_510500'])-1)*100:+.2f}%</td><td class='num'>100.0%</td></tr>
            <tr class='muted'><td>基准：中证1000ETF (512100)</td><td class='num'>{float(ln['nav_bh_512100']):.4f}</td><td class='num'>{(float(ln['nav_bh_512100'])-1)*100:+.2f}%</td><td class='num'>100.0%</td></tr>
          </tbody></table>
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>口径二明日开盘执行单 · {cut}</title>
<style>
  body {{ font-family: "Microsoft YaHei", -apple-system, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; line-height:1.55; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  .hero {{ background:#0f172a; color:#f8fafc; border-radius:12px; padding:20px 24px; margin-bottom:18px; }}
  .hero h1 {{ margin:0 0 8px 0; font-size:20px; }}
  .badges {{ display:flex; gap:10px; flex-wrap:wrap; margin-top:10px; }}
  .badge {{ padding:4px 12px; border-radius:999px; font-size:13px; font-weight:600; background:{badge_bg}; color:#fff; }}
  .badge.sec {{ background:#334155; }}
  .meta {{ font-size:12px; color:#cbd5e1; margin-top:10px; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:18px 20px; margin-bottom:16px; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
  h2 {{ margin:0 0 12px 0; font-size:16px; color:#1e293b; border-left:4px solid #2563eb; padding-left:10px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #e2e8f0; text-align:left; }}
  th {{ background:#f1f5f9; color:#334155; font-weight:600; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .strong {{ font-weight:700; color:#0f172a; }}
  .muted {{ color:#64748b; }}
  .pill {{ padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600; }}
  .pill.ok {{ background:#dcfce7; color:#166534; }}
  .pill.skip {{ background:#fee2e2; color:#991b1b; }}
  .empty {{ color:#475569; background:#f8fafc; padding:12px; border-radius:6px; margin:0; }}
  .note {{ font-size:12px; color:#475569; margin-top:10px; background:#f8fafc; padding:10px 12px; border-radius:6px; }}
  code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:12px; }}
</style></head><body><div class="wrap">
  <div class="hero">
    <h1>口径二（全定量双引擎）· 明日开盘执行单 · 截止 {cut}</h1>
    <div class="badges">
      <span class="badge">{badge_txt}</span>
      <span class="badge sec">{nonc_badge}</span>
      <span class="badge sec">breadth60 = {m['breadth60']:.3f} (MA5 {m['b_ma5']:.3f} / MA10 {m['b_ma10']:.3f} / MA20 {m['b_ma20']:.3f})</span>
      <span class="badge sec">三形态新信号 {len(ctx['stock_candidates'])} 只 / 可开 {sum(1 for s in ctx['stock_candidates'] if s['action']=='可开仓')} 只</span>
    </div>
    <div class="meta">总资金 ¥{ctx['capital']:,.0f}（ETF核心 ¥{ctx['etf_capital']:,.0f} + 个股卫星 ¥{ctx['stock_capital']:,.0f}） · 版本 {K2.ENGINE_VERSION} · 哈希 {ctx['engine_hash'][:16]} · 账本 signals={ctx['sig_status']} / nav={ctx['nav_status']}</div>
  </div>

  <div class="card">
    <h2>一、Engine 1 · ETF 核心仓（明日开盘调仓，510500 + 512100 等权）</h2>
    <table><thead><tr><th>代码</th><th>名称</th><th class='num'>核心仓权重</th><th class='num'>参考昨收</th><th class='num'>目标金额</th><th class='num'>建议目标股数</th><th class='num'>预计市值</th></tr></thead>
    <tbody>{"".join(etf_rows_html)}</tbody></table>
    <div class="note">主信号 Core-Smooth：s5={int(m['s5'])} / s10={int(m['s10'])} / s20={int(m['s20'])}（零空洞三周期宽度扩张，band=0.01，min_hold=2日，b&gt;0.80 强尾风直通）。严格样本外 2017–2026（0%现金）50/50双引擎年化 +8.16%、回撤 -20.02%、夏普 0.72（含2%货基 +9.28%、夏普 0.81；2021–2026 夏普 0.91~1.00）。</div>
  </div>

  <div class="card">
    <h2>二、Engine 2 · 三形态个股卫星仓（冻结信号 + 持仓同行业限 1 只，已持仓 {len(ctx['open_positions'])}/5）</h2>
    {stk_html}
    <div class="note">次日开盘核验：一字涨停或开盘价 ≤ 止损位一律放弃；请以明日实际开盘价重算 1% 风险股数。持仓登记表：<code>systematic_k2/ledger/k2_stock_positions.csv</code>。</div>
  </div>

  {nav_html}

  <div class="card">
    <h2>四、近 10 个交易日宽度轨迹（零未来函数核验）</h2>
    <table><thead><tr><th>日期</th><th class='num'>全A涨跌</th><th class='num'>breadth60</th><th class='num'>MA5</th><th class='num'>MA10</th><th class='num'>MA20</th><th class='num'>20日涨跌</th><th class='num'>环境档</th><th class='num'>Core-Smooth</th><th class='num'>Shadow-NonC</th></tr></thead>
    <tbody>{"".join(macro_rows)}</tbody></table>
  </div>
</div></body></html>
"""


def run_daily(run_dir: Path | None = None, capital: float = 300_000.0,
              etf_share: float = 0.50, ledger_dir: Path = K2.LEDGER_DIR,
              reports_dir: Path = K2.REPORTS_DIR, no_ledger: bool = False) -> dict:
    rdir = run_dir if run_dir is not None else K2.latest_run_dir()
    mkt_raw = pd.read_csv(rdir / "market.csv")
    scan_res = json.loads((rdir / "scan_result.json").read_text(encoding="utf8"))
    cut = str(scan_res["cut"])[:10]

    macro_df = K2.compute_macro_signals(mkt_raw)
    macro_df = macro_df[macro_df["date"] <= pd.Timestamp(cut)].reset_index(drop=True)
    if macro_df.empty or str(macro_df["date"].iloc[-1].date()) != cut:
        raise RuntimeError(f"market.csv 末日与 scan_result cut={cut} 不一致")

    last_m = macro_df.iloc[-1].to_dict()
    etf_bars = {}
    etf_prices = {}
    for mkt_c, code, _ in K2.ETF_BENCH_LIST:
        bar = K2.load_etf_bar_on_or_before(mkt_c, code, cut)
        if bar is not None:
            etf_bars[bar["symbol"]] = bar
            etf_prices[bar["symbol"]] = bar["close"]

    etf_capital = capital * etf_share
    stock_capital = capital * (1.0 - etf_share)
    etf_orders = K2.compute_etf_orders(etf_capital, float(last_m["w_core"]), etf_prices)
    nonc_orders = K2.compute_etf_orders(etf_capital, float(last_m["w_nonc"]), etf_prices)

    sector_map = K2.load_stock_sector_map()
    pos_path = ledger_dir / "k2_stock_positions.csv"
    open_positions = K2.load_open_stock_positions(pos_path)
    stock_candidates = K2.extract_stock_candidates_for_cut(
        scan_res, cut, sector_map, open_positions, stock_capital,
        cap=5, max_per_sector=1, risk_pct=0.01,
    )

    eng_hash = K2.engine_sha256()
    sig_ledger_path = ledger_dir / "k2_daily_signals.csv"
    nav_ledger_path = ledger_dir / "k2_paper_nav.csv"

    if no_ledger:
        sig_status, nav_status = "dry_run", "dry_run"
    else:
        # First settle TODAY's paper NAV using YESTERDAY's signal (strictly before appending today's signal!)
        nav_status = K2.settle_paper_nav(sig_ledger_path, nav_ledger_path, cut, etf_bars, eng_hash)
        sig_row = dict(
            signal_date=cut,
            breadth60=round(float(last_m["breadth60"]), 6),
            b_ma5=round(float(last_m["b_ma5"]), 6),
            b_ma10=round(float(last_m["b_ma10"]), 6),
            b_ma20=round(float(last_m["b_ma20"]), 6),
            r20=round(float(last_m["r20"]), 6) if np.isfinite(last_m["r20"]) else "",
            env_tier=str(last_m["env_tier"]),
            s5=int(last_m["s5"]), s10=int(last_m["s10"]), s20=int(last_m["s20"]),
            w_core=round(float(last_m["w_core"]), 6),
            w_nonc=round(float(last_m["w_nonc"]), 6),
            px_510300=round(etf_prices.get("sh510300", np.nan), 4) if "sh510300" in etf_prices else "",
            px_510500=round(etf_prices.get("sh510500", np.nan), 4) if "sh510500" in etf_prices else "",
            px_512100=round(etf_prices.get("sh512100", np.nan), 4) if "sh512100" in etf_prices else "",
            n_stock_new=len(stock_candidates),
            n_stock_exec=sum(1 for s in stock_candidates if s["action"] == "可开仓"),
            stock_syms=";".join(f"{s['sym']}:{s['form']}:{s['action']}" for s in stock_candidates),
            engine_version=K2.ENGINE_VERSION,
            engine_hash=eng_hash,
        )
        sig_status = K2.append_signal_ledger(sig_ledger_path, sig_row)

    recent_macro = []
    for r in macro_df.tail(10).itertuples():
        recent_macro.append(dict(
            date=str(r.date.date()), ret=float(r.ret), breadth60=float(r.breadth60),
            b_ma5=float(r.b_ma5), b_ma10=float(r.b_ma10), b_ma20=float(r.b_ma20),
            r20=float(r.r20), env_tier=str(r.env_tier), w_core=float(r.w_core), w_nonc=float(r.w_nonc),
        ))

    ctx = dict(
        cut=cut, run_dir=str(rdir), capital=capital, etf_share=etf_share,
        etf_capital=etf_capital, stock_capital=stock_capital,
        macro=last_m, recent_macro=recent_macro,
        etf_orders=etf_orders, nonc_orders=nonc_orders,
        stock_candidates=stock_candidates, open_positions=open_positions,
        paper_nav_rows=K2.load_csv_rows(nav_ledger_path),
        engine_hash=eng_hash, sig_status=sig_status, nav_status=nav_status,
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    md_text = render_markdown(ctx)
    html_text = render_html(md_text, ctx)
    md_path = reports_dir / f"k2_order_{cut}.md"
    html_path = reports_dir / f"k2_order_{cut}.html"
    json_path = reports_dir / f"k2_order_{cut}.json"
    md_path.write_text(md_text, encoding="utf8")
    html_path.write_text(html_text, encoding="utf8")
    # Clean JSON serialization
    jctx = dict(ctx)
    jctx["macro"] = {k: (str(v.date()) if isinstance(v, pd.Timestamp) else (float(v) if isinstance(v, (np.floating,)) else (int(v) if isinstance(v, (np.integer,)) else v))) for k, v in last_m.items()}
    json_path.write_text(json.dumps(jctx, ensure_ascii=False, indent=2), encoding="utf8")
    ctx["md_path"] = str(md_path)
    ctx["html_path"] = str(html_path)
    return ctx


def main():
    ap = argparse.ArgumentParser(description="口径二（全定量双引擎）每日盘后执行与前瞻记账")
    ap.add_argument("--run", default=None, help="指定 research-v2/local_runs/<dir>（默认取最新）")
    ap.add_argument("--capital", type=float, default=300_000.0, help="总资金（默认 300000 元）")
    ap.add_argument("--etf-share", type=float, default=0.50, help="ETF核心仓占比（默认 0.50；设 1.0 为纯ETF模式）")
    ap.add_argument("--dry-run", action="store_true", help="试运行，不写账本")
    args = ap.parse_args()

    ctx = run_daily(
        run_dir=Path(args.run) if args.run else None,
        capital=args.capital,
        etf_share=args.etf_share,
        no_ledger=args.dry_run,
    )
    m = ctx["macro"]
    print("=" * 78)
    print(f"[口径二每日执行单] 截止日: {ctx['cut']} | 引擎: {K2.ENGINE_VERSION}")
    print(f"市场宽度: breadth60={m['breadth60']:.3f} (MA5={m['b_ma5']:.3f} / MA10={m['b_ma10']:.3f} / MA20={m['b_ma20']:.3f}) | 环境={m['env_tier']}")
    print(f"Engine 1 ETF核心目标仓位: Core-Smooth={m['w_core']*100:.1f}% | 影子非C={m['w_nonc']*100:.0f}%")
    for o in ctx["etf_orders"]:
        print(f"  -> {o['code']} {o['name']}: 权重 {o['sleeve_weight_pct']:5.1f}% | 目标 {o['target_shares']:,} 股 (约 ¥{o['est_amt']:,.0f})")
    n_exec = sum(1 for s in ctx["stock_candidates"] if s["action"] == "可开仓")
    print(f"Engine 2 三形态卫星新信号: {len(ctx['stock_candidates'])} 只 (通过行业限1可开仓: {n_exec} 只)")
    print(f"账本状态: signals={ctx['sig_status']} | paper_nav={ctx['nav_status']}")
    print(f"执行单已生成: {ctx['html_path']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
