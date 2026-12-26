#!/usr/bin/env python3
"""口径二（全定量双引擎）每日盘后执行脚本。

只读复用 research-v2/local_runs/<cut>_*/ 的产出（market.csv + scan_result.json）与 kdata 行情，
绝不改动任何口径一冻结文件。

输出：
  1. systematic_k2/ledger/k2_daily_signals.csv  （append-only，带引擎 SHA256 哈希）
  2. systematic_k2/ledger/k2_paper_nav.csv      （append-only，含漏跑缺口检测/补结与 Shadow-Deadband 影子轨）
  3. systematic_k2/reports/k2_order_<cut>.md    （明日开盘执行单 Markdown）
  4. systematic_k2/reports/k2_order_<cut>.html  （明日开盘执行单 HTML，可直接浏览器打开）
  5. systematic_k2/reports/k2_order_<cut>.json  （结构化摘要，供 ops_monitor 告警联动）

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
    stk_exits = ctx["stock_exits"]
    open_pos = ctx["open_positions"]
    nav_rows = ctx["paper_nav_rows"]
    alerts = ctx["alerts"]

    w_core = float(m["w_core"])
    w_db_next = float(ctx["w_db_next"])
    w_nonc = float(m["w_nonc"])
    prev_w_core = ctx["prev_w_core"]
    etf_used = sum(o["est_amt"] for o in etf_orders)
    etf_cash = max(0.0, etf_cap - etf_used)
    n_exec = sum(1 for s in stk_cands if s["action"] == "可开仓")
    n_exit_sell = sum(1 for e in stk_exits if e["exit_action"] == "明日开盘卖出")

    headline = (
        f"截止日 **{cut}** | 全A宽度 `breadth60={m['breadth60']:.3f}` "
        f"(MA5={m['b_ma5']:.3f} / MA10={m['b_ma10']:.3f} / MA20={m['b_ma20']:.3f}, 20日涨跌={m['r20']*100:+.2f}%, 环境档={m['env_tier']}) | "
        f"**ETF主仓 `{w_core*100:.1f}%`**（影子死区 `{w_db_next*100:.1f}%` / 影子非C `{w_nonc*100:.0f}%`）| "
        f"**卫星仓：待卖出 `{n_exit_sell}` 只 / 新开候选 `{len(stk_cands)}` 只（可开 `{n_exec}` 只）**"
    )

    lines = [
        f"# 口径二 · 明日开盘执行单（截止 {cut}）",
        "",
        f"> {headline}",
        "",
        f"- 总资金口径：**¥{cap_tot:,.0f}**（ETF核心仓 `¥{etf_cap:,.0f}` [{ctx['etf_share']*100:.0f}%] + 三形态个股卫星仓 `¥{stk_cap:,.0f}` [{(1-ctx['etf_share'])*100:.0f}%]）",
        f"- 引擎版本：`{K2.ENGINE_VERSION}` | 规则哈希：`{ctx['engine_hash'][:16]}...` | 账本写入：`signals={ctx['sig_status']}`、`paper_nav={ctx['nav_status']}`",
    ]
    if alerts:
        lines += ["", "> **⚠️ 运维与账本告警**："]
        for a in alerts:
            lines.append(f"> - {a}")

    dw_note = ""
    if prev_w_core is not None:
        dw = w_core - prev_w_core
        db_skip = (0 < abs(dw) < K2.DEADBAND_THRESHOLD - 1e-9)
        dw_note = (
            f"相对前日执行仓位 `{prev_w_core*100:.1f}%` 变动 **`{dw*100:+.1f}%`**"
            + ("（⚡ 单档小幅变动 `<50%`，影子死区轨跳过本次调仓以省摩擦；`v1.0` 主仓仍按冻结规则执行）" if db_skip else "")
        )

    lines += [
        "",
        "---",
        "",
        "## 一、Engine 1 · ETF 核心仓（明日开盘调仓指令）",
        "",
        f"主信号 **`v1.0` Core-Smooth（冻结不改参）**：`s5={int(m['s5'])}`, `s10={int(m['s10'])}`, `s20={int(m['s20'])}` → 目标权益仓位 **`{w_core*100:.1f}%`**（四档：`0% / 33.3% / 66.7% / 100%`）。{dw_note}",
        "",
        "| 标的 | 名称 | 目标权重 | 变动Δ | 动作 | 参考昨收 | 目标金额(元) | 昨收估算目标股数 | 估算变动股数 |",
        "|---|---|---:|---:|:---:|---:|---:|---:|---:|",
    ]
    for o in etf_orders:
        px_s = f"{o['ref_close']:.3f}" if o["ref_close"] is not None else "N/A"
        dw_s = f"{o['delta_weight_pct']:+.1f}%" if o["delta_weight_pct"] is not None else "—"
        ds_s = f"{o['est_delta_shares']:+,}" if o["est_delta_shares"] is not None else "—"
        lines.append(
            f"| `{o['code']}` | {o['name']} | {o['sleeve_weight_pct']:.1f}% | {dw_s} | {o['rebal_action']} | {px_s} | "
            f"{o['target_amt']:,.0f} | **{o['target_shares']:,}** | {ds_s} |"
        )
    lines.append(
        f"| `511880` | 闲置现金/货币ETF/逆回购 | {(1.0 - w_core)*100:.1f}% | — | 现金池 | — | "
        f"{etf_cash:,.0f} | 按剩余资金配置 | — |"
    )

    lines += [
        "",
        "> **明日开盘重算提醒**：上表股数仅按昨收参考价估算；明日 09:30 开盘请按**实际开盘价**重算 100 股整数倍 `floor(目标金额 / 实际开盘价 / 100) × 100`。",
        f"> **影子对照 ①（`Shadow-Deadband |Δw|≥50%`）**：目标仓位 **`{w_db_next*100:.1f}%`**（跳过单档 33.3% 抖动，年调仓 62.6→23.2 次；仅并行记账，不改 `v1.0` 主仓）。",
        f"> **影子对照 ②（`Shadow-NonC` 低仓狙击）**：当前环境 `{m['env_tier']}` → 目标仓位 **`{w_nonc*100:.0f}%`**"
        + ("（510500/512100 各半仓：" + "，".join(f"{o['code']} {o['target_shares']:,}股" for o in nonc_orders) + "）" if w_nonc > 0 else "（空仓守现金/货币ETF）")
        + "。",
        "",
        "### 最近 10 个交易日宽度轨迹（确认无毛刺）",
        "",
        "| 日期 | 全A涨跌 | breadth60 | MA5 | MA10 | MA20 | 20日涨跌 | 环境档 | v1.0 Core | Shadow-DB | Shadow-NonC |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|",
    ]
    for r in ctx["recent_macro"]:
        lines.append(
            f"| {r['date']} | {r['ret']*100:+.2f}% | {r['breadth60']:.3f} | {r['b_ma5']:.3f} | "
            f"{r['b_ma10']:.3f} | {r['b_ma20']:.3f} | {r['r20']*100:+.2f}% | {r['env_tier']} | "
            f"**{r['w_core']*100:.1f}%** | {r['w_core_db']*100:.1f}% | {r['w_nonc']*100:.0f}% |"
        )

    lines += [
        "",
        "---",
        "",
        "## 二、Engine 2 · 三形态个股卫星仓（自动退出巡检 + 行业强校验去重）",
        "",
        f"### 二(A)、现有卫星持仓自动退出巡检与保护线清单（当前在途：**{len(open_pos)} / 5 只**，待卖出：**{n_exit_sell}** 只）",
        "",
    ]
    if not stk_exits:
        lines.append("当前无登记在途卫星持仓（台账：`systematic_k2/ledger/k2_stock_positions.csv`）。实际开仓后填入该 CSV，次日将自动巡检止损线、15% 移动保护线与 60 日到期并强制按 `stock_sector.parquet` 校验行业。")
    else:
        lines += [
            "| 代码 | 名称 | 形态 | 权威行业 | 买入日 | 已持 | 成本 | 现收 | 盈亏 | 最高收 | 保护线(max止损,0.85最高收) | 明日指令 | 判定说明 |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|:---:|---|",
        ]
        for e in stk_exits:
            hd = f"{e['holding_days']}日" if e["holding_days"] is not None else "—"
            ep = f"{e['entry_price']:.2f}" if e["entry_price"] is not None else "—"
            cc = f"{e['cur_close']:.2f}" if e["cur_close"] is not None else "—"
            pnl = f"{e['pnl_pct']:+.1f}%" if e["pnl_pct"] is not None else "—"
            hc = f"{e['highest_close']:.2f}" if e["highest_close"] is not None else "—"
            pr = f"{e['protect_line']:.2f}" if e["protect_line"] is not None else "—"
            lines.append(
                f"| `{e['sym']}` | {e['name']} | {e['form']} | {e['sector_name']} | {e['buy_date']} | {hd} | {ep} | {cc} | {pnl} | {hc} | {pr} | **{e['exit_action']}** | {e['exit_reason']} |"
            )

    lines += [
        "",
        f"### 二(B)、今日冻结三形态新开仓候选（新信号 `{len(stk_cands)}` 只，通过行业限 1 可开 `{n_exec}` 只）",
        "",
    ]
    if not stk_cands:
        lines.append("今日冻结三形态（平台均衡 / VCP严格 / trough长底部）**无新确认信号**。")
    else:
        lines += [
            "| 代码 | 名称 | 形态 | 权威行业 | 参考收 | 止损位 | 宽度 | 动作 | 原因/口径 | 昨收估算股数 | 预计金额 |",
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
        "## 三、真正样本外前瞻纸面净值（自 `2026-12-26` 冻结起算，含缺口检测）",
        "",
    ]
    if nav_rows:
        last_n = nav_rows[-1]
        tot_turn_core = sum(float(r.get("turn_core", 0) or 0) for r in nav_rows)
        tot_turn_db = sum(float(r.get("turn_db", 0) or 0) for r in nav_rows)
        n_sw_core = sum(1 for r in nav_rows if float(r.get("turn_core", 0) or 0) > 1e-6)
        n_sw_db = sum(1 for r in nav_rows if float(r.get("turn_db", 0) or 0) > 1e-6)
        nav_bh_eq = 0.5 * float(last_n["nav_bh_510500"]) + 0.5 * float(last_n["nav_bh_512100"])
        lines += [
            f"已累计前瞻交易日：**{len(nav_rows)} 天**（起点 `{nav_rows[0]['date']}` = 1.0000，最新结算 `{last_n['date']}`，累计缺口天数：`{len(ctx['nav_gaps'])}`）：",
            "",
            "| 组合 / 基准 | 最新净值 | 累计收益 | 当日执行仓位 | 累计切换 / 单边换手 |",
            "|---|---:|---:|---:|---:|",
            f"| **`v1.0` ETF核心 (Core-Smooth 510500+512100)** | {float(last_n['nav_core_etf']):.4f} | {(float(last_n['nav_core_etf'])-1)*100:+.2f}% | {float(last_n['w_core_exec'])*100:.1f}% | {n_sw_core}次 / {tot_turn_core:.2f}x |",
            f"| 影子对照 ① `Shadow-Deadband` (`\\|Δw\\|≥50%`) | {float(last_n.get('nav_core_db', last_n['nav_core_etf'])):.4f} | {(float(last_n.get('nav_core_db', last_n['nav_core_etf']))-1)*100:+.2f}% | {float(last_n.get('w_db_exec', last_n['w_core_exec']))*100:.1f}% | {n_sw_db}次 / {tot_turn_db:.2f}x |",
            f"| 影子对照 ② `Shadow-NonC` (低仓狙击) | {float(last_n['nav_nonc_etf']):.4f} | {(float(last_n['nav_nonc_etf'])-1)*100:+.2f}% | {float(last_n['w_nonc_exec'])*100:.0f}% | — |",
            f"| **验收基准：510500+512100 等权买入持有** | {nav_bh_eq:.4f} | {(nav_bh_eq-1)*100:+.2f}% | 100.0% | 0次 |",
            f"| 基准：沪深300ETF (510300) 买入持有 | {float(last_n['nav_bh_510300']):.4f} | {(float(last_n['nav_bh_510300'])-1)*100:+.2f}% | 100.0% | 0次 |",
        ]
    else:
        lines.append("纸面净值尚未初始化。")

    lines += [
        "",
        "---",
        "",
        "## 四、历史分段留出参考（⚠️ 非严格样本外）与写死的前瞻验收纪律",
        "",
        "> 架构比选曾检视 2017–2026 数据，下表为**历史分段留出参考（非严格样本外）**；**真正的严格样本外从 2026-12-26 冻结起算**。`v1.0` 历史单边换手 **28.5x/年（62.6 次/年）**，往返费用每升 0.10% 约损 1.5%/年。",
        "",
        "| 组合（拆分复权 510500+512100 ETF + 冻结三形态S1） | 2017–2026 年化 | 最大回撤 | 夏普 | 2021–2026 年化 / 夏普 | 单边换手 |",
        "|---|---:|---:|---:|---:|---:|",
        "| 纯ETF · `v1.0` Core-Smooth（0.10% 费 / 0.20% 费） | +7.22% / +5.70% | -22.96% / -27.12% | 0.55 / 0.46 | +9.01% / 0.67 | 28.5x/年 |",
        "| 纯ETF · `Shadow-Deadband`（`\\|Δw\\|≥50%`，0.10% / 0.20% 费） | +6.04% / +5.11% | -21.96% / -24.82% | 0.52 / 0.45 | +8.99% / 0.73 | **17.5x/年** |",
        "| **50/50双引擎 · Core-Smooth + S1（0% 现金）** | **+8.16%** | **-20.02%** | **0.72** | **+10.58% / 0.91** | — |",
        "| **50/50双引擎 · Core-Smooth + S1（含 2% 货基）** | **+9.28%** | **-19.46%** | **0.81** | **+11.74% / 1.00** | — |",
        "| 基准：510300 / 510500 / 512100 买入持有 | +1.60% / -0.38% / -0.68% | -45%～-48% | 0.10～0.18 | -4.8%～-1.4% | 0x |",
        "",
        "**前瞻验收红线（中途严禁改参）**：",
        "1. **阶段检查点（`2027-02-22`）**：用前瞻实盘数据对照「K2 低宽度试探扩张拿仓 vs 站稳跟随/Shadow-NonC C 级空仓」及「`v1.0` vs `Shadow-Deadband`」；",
        "2. **正式验收门（自 `2026-12-26` 起算）**：满 **12 个月** 或 **20 次档位切换** 后，ETF 核心仓须**跑赢等权 `510500+512100` 买入持有且最大回撤更小**，否则降级为影子观察；",
        "3. **独立复现**：`python -X utf8 -B systematic_k2/reproduce_k2.py`（基于随库 `systematic_k2/repro_data/*.csv`）。",
    ]
    return "\n".join(lines) + "\n"


def render_html(md_text: str, ctx: dict) -> str:
    """Clean, self-contained HTML order card (zero external assets)."""
    m = ctx["macro"]
    cut = ctx["cut"]
    w_core = float(m["w_core"])
    w_db_next = float(ctx["w_db_next"])
    w_nonc = float(m["w_nonc"])
    badge_bg = "#16a34a" if w_core >= 0.66 else ("#d97706" if w_core > 0 else "#475569")
    badge_txt = f"v1.0 ETF主仓 {w_core*100:.1f}%"
    db_badge = f"影子死区(|Δw|≥50%) {w_db_next*100:.1f}%"
    nonc_badge = f"影子非C {w_nonc*100:.0f}% ({m['env_tier']})"
    n_exit_sell = sum(1 for e in ctx["stock_exits"] if e["exit_action"] == "明日开盘卖出")

    alert_html = ""
    if ctx["alerts"]:
        items = "".join(f"<li>{html.escape(a)}</li>" for a in ctx["alerts"])
        alert_html = f"<div class='alert-box'><strong>⚠️ 账本 / 持仓校验告警（请先核查）：</strong><ul>{items}</ul></div>"

    etf_rows_html = []
    etf_used = sum(o["est_amt"] for o in ctx["etf_orders"])
    etf_cash = max(0.0, ctx["etf_capital"] - etf_used)
    for o in ctx["etf_orders"]:
        px = f"{o['ref_close']:.3f}" if o["ref_close"] is not None else "N/A"
        dw_s = f"{o['delta_weight_pct']:+.1f}%" if o["delta_weight_pct"] is not None else "—"
        ds_s = f"{o['est_delta_shares']:+,} 股" if o["est_delta_shares"] is not None else "—"
        etf_rows_html.append(
            f"<tr><td><code>{o['code']}</code></td><td>{html.escape(o['name'])}</td>"
            f"<td class='num'>{o['sleeve_weight_pct']:.1f}%</td><td class='num'>{dw_s}</td>"
            f"<td>{html.escape(o['rebal_action'])}</td><td class='num'>{px}</td>"
            f"<td class='num'>¥{o['target_amt']:,.0f}</td><td class='num strong'>{o['target_shares']:,} 股</td>"
            f"<td class='num'>{ds_s}</td></tr>"
        )
    etf_rows_html.append(
        f"<tr class='muted'><td><code>511880</code></td><td>闲置现金 / 货币ETF / 逆回购</td>"
        f"<td class='num'>{(1-w_core)*100:.1f}%</td><td class='num'>—</td><td>现金池</td><td class='num'>—</td>"
        f"<td class='num'>¥{etf_cash:,.0f}</td><td class='num'>按余额配置</td><td class='num'>—</td></tr>"
    )

    if not ctx["stock_exits"]:
        exit_html = "<p class='empty'>当前无在途卫星持仓（台账 <code>systematic_k2/ledger/k2_stock_positions.csv</code> 为空）。开仓后填入该 CSV，次日自动巡检保护线与 60 日到期并强制核验行业。</p>"
    else:
        erows = []
        for e in ctx["stock_exits"]:
            cls = "sell" if e["exit_action"] == "明日开盘卖出" else ("warn" if e["exit_action"] == "待核验" else "ok")
            hd = f"{e['holding_days']}日" if e["holding_days"] is not None else "—"
            ep = f"{e['entry_price']:.2f}" if e["entry_price"] is not None else "—"
            cc = f"{e['cur_close']:.2f}" if e["cur_close"] is not None else "—"
            pnl = f"{e['pnl_pct']:+.1f}%" if e["pnl_pct"] is not None else "—"
            hc = f"{e['highest_close']:.2f}" if e["highest_close"] is not None else "—"
            pr = f"{e['protect_line']:.2f}" if e["protect_line"] is not None else "—"
            erows.append(
                f"<tr><td><code>{html.escape(e['sym'])}</code></td><td>{html.escape(e['name'])}</td>"
                f"<td>{html.escape(e['form'])}</td><td>{html.escape(e['sector_name'])}</td>"
                f"<td>{html.escape(e['buy_date'])}</td><td class='num'>{hd}</td>"
                f"<td class='num'>{ep}</td><td class='num'>{cc}</td><td class='num'>{pnl}</td>"
                f"<td class='num'>{hc}</td><td class='num strong'>{pr}</td>"
                f"<td><span class='pill {cls}'>{html.escape(e['exit_action'])}</span></td>"
                f"<td>{html.escape(e['exit_reason'])}</td></tr>"
            )
        exit_html = (
            "<table><thead><tr><th>代码</th><th>名称</th><th>形态</th><th>权威行业</th><th>买入日</th>"
            "<th class='num'>已持</th><th class='num'>成本</th><th class='num'>现收</th><th class='num'>盈亏</th>"
            "<th class='num'>最高收</th><th class='num'>保护线</th><th>明日指令</th><th>判定说明</th></tr></thead>"
            "<tbody>" + "".join(erows) + "</tbody></table>"
        )

    if not ctx["stock_candidates"]:
        stk_html = "<p class='empty'>今日冻结三形态（平台均衡 / VCP严格 / trough长底部）无新确认信号。</p>"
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
            "<table><thead><tr><th>代码</th><th>名称</th><th>形态</th><th>权威行业</th>"
            "<th class='num'>参考收</th><th class='num'>止损位</th><th class='num'>宽度</th>"
            "<th>动作</th><th>原因/口径</th><th class='num'>估算股数</th><th class='num'>预计金额</th></tr></thead>"
            "<tbody>" + "".join(srows) + "</tbody></table>"
        )

    macro_rows = []
    for r in ctx["recent_macro"]:
        macro_rows.append(
            f"<tr><td>{r['date']}</td><td class='num'>{r['ret']*100:+.2f}%</td>"
            f"<td class='num strong'>{r['breadth60']:.3f}</td><td class='num'>{r['b_ma5']:.3f}</td>"
            f"<td class='num'>{r['b_ma10']:.3f}</td><td class='num'>{r['b_ma20']:.3f}</td>"
            f"<td class='num'>{r['r20']*100:+.2f}%</td><td class='num'>{r['env_tier']}</td>"
            f"<td class='num strong'>{r['w_core']*100:.1f}%</td><td class='num'>{r['w_core_db']*100:.1f}%</td>"
            f"<td class='num'>{r['w_nonc']*100:.0f}%</td></tr>"
        )

    nav_html = ""
    if ctx["paper_nav_rows"]:
        ln = ctx["paper_nav_rows"][-1]
        nav_bh_eq = 0.5 * float(ln["nav_bh_510500"]) + 0.5 * float(ln["nav_bh_512100"])
        tot_tc = sum(float(r.get("turn_core", 0) or 0) for r in ctx["paper_nav_rows"])
        tot_tdb = sum(float(r.get("turn_db", 0) or 0) for r in ctx["paper_nav_rows"])
        nav_html = f"""
        <div class="card">
          <h2>三、真样本外前瞻纸面净值（自 2026-12-26 冻结起算 · 已跟踪 {len(ctx['paper_nav_rows'])} 日，缺口记录 {len(ctx['nav_gaps'])} 处）</h2>
          <table><thead><tr><th>策略 / 基准</th><th class='num'>最新净值</th><th class='num'>累计收益</th><th class='num'>当日执行仓位</th><th class='num'>累计单边换手</th></tr></thead>
          <tbody>
            <tr><td class='strong'>v1.0 ETF核心 (Core-Smooth 510500+512100)</td><td class='num strong'>{float(ln['nav_core_etf']):.4f}</td><td class='num'>{(float(ln['nav_core_etf'])-1)*100:+.2f}%</td><td class='num'>{float(ln['w_core_exec'])*100:.1f}%</td><td class='num'>{tot_tc:.2f}x</td></tr>
            <tr><td>影子对照 ① Shadow-Deadband (|Δw|≥50%)</td><td class='num'>{float(ln.get('nav_core_db', ln['nav_core_etf'])):.4f}</td><td class='num'>{(float(ln.get('nav_core_db', ln['nav_core_etf']))-1)*100:+.2f}%</td><td class='num'>{float(ln.get('w_db_exec', ln['w_core_exec']))*100:.1f}%</td><td class='num'>{tot_tdb:.2f}x</td></tr>
            <tr><td>影子对照 ② Shadow-NonC (低仓狙击)</td><td class='num'>{float(ln['nav_nonc_etf']):.4f}</td><td class='num'>{(float(ln['nav_nonc_etf'])-1)*100:+.2f}%</td><td class='num'>{float(ln['w_nonc_exec'])*100:.0f}%</td><td class='num'>—</td></tr>
            <tr class='muted'><td class='strong'>验收基准：510500+512100 等权买入持有</td><td class='num'>{nav_bh_eq:.4f}</td><td class='num'>{(nav_bh_eq-1)*100:+.2f}%</td><td class='num'>100.0%</td><td class='num'>0.00x</td></tr>
            <tr class='muted'><td>基准：沪深300ETF (510300)</td><td class='num'>{float(ln['nav_bh_510300']):.4f}</td><td class='num'>{(float(ln['nav_bh_510300'])-1)*100:+.2f}%</td><td class='num'>100.0%</td><td class='num'>0.00x</td></tr>
          </tbody></table>
          <div class="note">验收红线（写死不改参）：2027-02-22 阶段对照检查；满 12 个月或 20 次档位切换后须跑赢等权 510500+512100 买入持有且回撤更小，否则降级为影子。</div>
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>口径二明日开盘执行单 · {cut}</title>
<style>
  body {{ font-family: "Microsoft YaHei", -apple-system, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; line-height:1.55; }}
  .wrap {{ max-width:1160px; margin:0 auto; }}
  .hero {{ background:#0f172a; color:#f8fafc; border-radius:12px; padding:20px 24px; margin-bottom:18px; }}
  .hero h1 {{ margin:0 0 8px 0; font-size:20px; }}
  .badges {{ display:flex; gap:10px; flex-wrap:wrap; margin-top:10px; }}
  .badge {{ padding:4px 12px; border-radius:999px; font-size:13px; font-weight:600; background:{badge_bg}; color:#fff; }}
  .badge.sec {{ background:#334155; }}
  .badge.sell {{ background:#dc2626; }}
  .meta {{ font-size:12px; color:#cbd5e1; margin-top:10px; }}
  .alert-box {{ background:#fef2f2; border:1px solid #fecaca; border-left:5px solid #dc2626; color:#991b1b; border-radius:8px; padding:12px 16px; margin-bottom:16px; font-size:13px; }}
  .alert-box ul {{ margin:6px 0 0 18px; padding:0; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:18px 20px; margin-bottom:16px; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
  h2 {{ margin:0 0 12px 0; font-size:16px; color:#1e293b; border-left:4px solid #2563eb; padding-left:10px; }}
  h3 {{ margin:14px 0 8px 0; font-size:14px; color:#334155; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid #e2e8f0; text-align:left; }}
  th {{ background:#f1f5f9; color:#334155; font-weight:600; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .strong {{ font-weight:700; color:#0f172a; }}
  .muted {{ color:#64748b; }}
  .pill {{ padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600; white-space:nowrap; }}
  .pill.ok {{ background:#dcfce7; color:#166534; }}
  .pill.skip {{ background:#f1f5f9; color:#475569; }}
  .pill.sell {{ background:#fee2e2; color:#991b1b; }}
  .pill.warn {{ background:#fef3c7; color:#92400e; }}
  .empty {{ color:#475569; background:#f8fafc; padding:12px; border-radius:6px; margin:0; }}
  .note {{ font-size:12px; color:#475569; margin-top:10px; background:#f8fafc; padding:10px 12px; border-radius:6px; }}
  code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:12px; }}
</style></head><body><div class="wrap">
  <div class="hero">
    <h1>口径二（全定量双引擎）· 明日开盘执行单 · 截止 {cut}</h1>
    <div class="badges">
      <span class="badge">{badge_txt}</span>
      <span class="badge sec">{db_badge}</span>
      <span class="badge sec">{nonc_badge}</span>
      <span class="badge sec">breadth60 = {m['breadth60']:.3f} (MA5 {m['b_ma5']:.3f} / MA10 {m['b_ma10']:.3f} / MA20 {m['b_ma20']:.3f})</span>
      {"<span class='badge sell'>卫星待卖出 " + str(n_exit_sell) + " 只</span>" if n_exit_sell > 0 else ""}
      <span class="badge sec">三形态新信号 {len(ctx['stock_candidates'])} 只 / 可开 {sum(1 for s in ctx['stock_candidates'] if s['action']=='可开仓')} 只</span>
    </div>
    <div class="meta">总资金 ¥{ctx['capital']:,.0f}（ETF核心 ¥{ctx['etf_capital']:,.0f} + 个股卫星 ¥{ctx['stock_capital']:,.0f}） · 版本 {K2.ENGINE_VERSION} · 哈希 {ctx['engine_hash'][:16]} · 账本 signals={ctx['sig_status']} / nav={ctx['nav_status']}</div>
  </div>

  {alert_html}

  <div class="card">
    <h2>一、Engine 1 · ETF 核心仓（明日开盘调仓，510500 + 512100 等权）</h2>
    <table><thead><tr><th>代码</th><th>名称</th><th class='num'>目标权重</th><th class='num'>变动Δ</th><th>动作</th><th class='num'>参考昨收</th><th class='num'>目标金额</th><th class='num'>昨收估算目标股数</th><th class='num'>估算变动股数</th></tr></thead>
    <tbody>{"".join(etf_rows_html)}</tbody></table>
    <div class="note">主信号 v1.0 Core-Smooth（冻结不改参）：s5={int(m['s5'])} / s10={int(m['s10'])} / s20={int(m['s20'])}。⚠️ 上表股数按昨收估算，明日开盘请按实际开盘价重算 100 股整数倍。历史分段留出参考（非严格样本外，2017–2026）：v1.0 单边换手 28.5x/年（0.10%费 +7.22% / 0.20%费 +5.71%）；并行影子死区 |Δw|≥50% 将换手降至 17.5x/年（年调仓 62.6→23.2次）。真样本外自 2026-12-26 冻结起算。</div>
  </div>

  <div class="card">
    <h2>二、Engine 2 · 三形态个股卫星仓（自动退出巡检 + 权威行业去重，在途 {len(ctx['open_positions'])}/5）</h2>
    <h3>二(A)、在途持仓自动退出巡检与保护线清单（待卖出 {n_exit_sell} 只）</h3>
    {exit_html}
    <h3>二(B)、今日冻结三形态新开仓候选</h3>
    {stk_html}
    <div class="note">次日开盘核验：一字涨停或开盘价 ≤ 止损位一律放弃；请以明日实际开盘价重算 1% 风险股数。持仓台账 <code>systematic_k2/ledger/k2_stock_positions.csv</code> 行业列已由 <code>01_data/stock_sector.parquet</code> 自动校验纠偏。</div>
  </div>

  {nav_html}

  <div class="card">
    <h2>四、近 10 个交易日宽度轨迹（零未来函数核验）</h2>
    <table><thead><tr><th>日期</th><th class='num'>全A涨跌</th><th class='num'>breadth60</th><th class='num'>MA5</th><th class='num'>MA10</th><th class='num'>MA20</th><th class='num'>20日涨跌</th><th class='num'>环境档</th><th class='num'>v1.0 Core</th><th class='num'>Shadow-DB</th><th class='num'>Shadow-NonC</th></tr></thead>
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
    etf_histories = {}
    etf_prices = {}
    for mkt_c, code, _ in K2.ETF_BENCH_LIST:
        sym = f"{mkt_c.lower()}{code}"
        hist = K2.load_etf_history_up_to(mkt_c, code, cut)
        if hist is not None and not hist.empty:
            etf_histories[sym] = hist
            last_r = hist.iloc[-1]
            etf_bars[sym] = dict(
                symbol=sym, date=str(last_r["date_str"]),
                open=float(last_r["open"]), close=float(last_r["close"]),
                prev_close=float(last_r["prev_close"]),
            )
            etf_prices[sym] = float(last_r["close"])

    sector_map = K2.load_stock_sector_map()
    pos_path = ledger_dir / "k2_stock_positions.csv"
    raw_open_positions = K2.load_open_stock_positions(pos_path)
    open_positions, sector_warnings = K2.validate_and_enrich_positions(raw_open_positions, sector_map)
    stock_exits = K2.evaluate_open_stock_exits(open_positions, cut)

    etf_capital = capital * etf_share
    stock_capital = capital * (1.0 - etf_share)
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
        # First settle TODAY's paper NAV (and catch up any missed trading days with explicit alerts!)
        nav_status = K2.settle_paper_nav(
            sig_ledger_path, nav_ledger_path, cut, etf_bars, eng_hash, etf_histories=etf_histories
        )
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
            w_core_db=round(float(last_m["w_core_db"]), 6),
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

    paper_nav_rows = K2.load_csv_rows(nav_ledger_path)
    nav_gaps = K2.inspect_nav_gaps(paper_nav_rows)
    prev_w_core = float(paper_nav_rows[-1]["w_core_exec"]) if paper_nav_rows else None
    prev_w_db = float(paper_nav_rows[-1].get("w_db_exec", prev_w_core)) if paper_nav_rows else 0.0
    w_db_next = K2.step_deadband_weight(prev_w_db, float(last_m["w_core"]), threshold=K2.DEADBAND_THRESHOLD)

    etf_orders = K2.compute_etf_orders(etf_capital, float(last_m["w_core"]), etf_prices, prev_w=prev_w_core)
    nonc_orders = K2.compute_etf_orders(etf_capital, float(last_m["w_nonc"]), etf_prices)

    alerts: list[str] = []
    if paper_nav_rows and str(paper_nav_rows[-1].get("gap_alert", "")).strip():
        alerts.append(f"纸面净值账本缺口告警（{cut}）：{paper_nav_rows[-1]['gap_alert']}")
    alerts.extend(sector_warnings)

    recent_macro = []
    for r in macro_df.tail(10).itertuples():
        recent_macro.append(dict(
            date=str(r.date.date()), ret=float(r.ret), breadth60=float(r.breadth60),
            b_ma5=float(r.b_ma5), b_ma10=float(r.b_ma10), b_ma20=float(r.b_ma20),
            r20=float(r.r20), env_tier=str(r.env_tier),
            w_core=float(r.w_core), w_core_db=float(r.w_core_db), w_nonc=float(r.w_nonc),
        ))

    ctx = dict(
        cut=cut, run_dir=str(rdir), capital=capital, etf_share=etf_share,
        etf_capital=etf_capital, stock_capital=stock_capital,
        macro=last_m, recent_macro=recent_macro,
        prev_w_core=prev_w_core, prev_w_db=prev_w_db, w_db_next=w_db_next,
        etf_orders=etf_orders, nonc_orders=nonc_orders,
        stock_exits=stock_exits, stock_candidates=stock_candidates,
        open_positions=open_positions, sector_warnings=sector_warnings,
        paper_nav_rows=paper_nav_rows, nav_gaps=nav_gaps, alerts=alerts,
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
    n_exit_sell = sum(1 for e in ctx["stock_exits"] if e["exit_action"] == "明日开盘卖出")
    print("=" * 78)
    print(f"[口径二每日执行单] 截止日: {ctx['cut']} | 引擎: {K2.ENGINE_VERSION}")
    print(f"市场宽度: breadth60={m['breadth60']:.3f} (MA5={m['b_ma5']:.3f} / MA10={m['b_ma10']:.3f} / MA20={m['b_ma20']:.3f}) | 环境={m['env_tier']}")
    print(f"Engine 1 ETF核心仓: v1.0={m['w_core']*100:.1f}% | 影子死区(|Δw|≥50%)={ctx['w_db_next']*100:.1f}% | 影子非C={m['w_nonc']*100:.0f}%")
    for o in ctx["etf_orders"]:
        ds = f" (Δ{o['est_delta_shares']:+,}股)" if o["est_delta_shares"] is not None else ""
        print(f"  -> {o['code']} {o['name']}: 权重 {o['sleeve_weight_pct']:5.1f}% | 昨收估算 {o['target_shares']:,} 股{ds} (约 ¥{o['est_amt']:,.0f})")
    n_exec = sum(1 for s in ctx["stock_candidates"] if s["action"] == "可开仓")
    print(f"Engine 2 个股卫星仓: 在途 {len(ctx['open_positions'])}/5 (明日待卖出: {n_exit_sell} 只) | 新信号: {len(ctx['stock_candidates'])} 只 (可开仓: {n_exec} 只)")
    print(f"账本状态: signals={ctx['sig_status']} | paper_nav={ctx['nav_status']}")
    for a in ctx["alerts"]:
        print(f"[ALERT] {a}")
    print(f"执行单已生成: {ctx['html_path']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
