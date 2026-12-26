#!/usr/bin/env python3
"""50 笔主观盲测题库与交互式打分器生成器（基于本地 kdata + qfq 缓存，零未来函数）。

相比旧版 10 笔静态脚本的升级：
  1. 样本量从 10 笔扩至 50 笔（2017 年后优先：20 平台均衡 + 15 VCP 严格 + 15 trough 长底部），
     并自动避开旧版 answers.json 已看过的 10 笔；
  2. 彻底适配本地 Windows 路径（kdata/parquet/day/none + research-v2/local_runs/qfq + 自动中文字体）；
  3. 每张图严格盲看：仅画确认日及之前 120 根 K 线 + MA20/MA60 + 确认价/失效位，隐去股票名、代码、真实日期；
  4. 生成独立交互网页 blind50_trainer.html：
     - 支持逐题标记「买 / 不买 / 观察」+ 必选「理由标签」+ 快捷键（1/2/3/←/→）+ 浏览器自动存档；
     - 完成后一键「揭晓并统计主观价值」，直接对比：
       * 选中（买）vs 放弃（不买）vs 系统全选（50笔基准）的平均 R、胜率、先摸+10% 比例；
       * 按理由标签拆分每类直觉的真实有效性（帮你留下有效直觉、砍掉反向直觉）；
       * 按三形态分别拆解主观加分还是减分；
     - 支持一键导出盲测记录 CSV。

用法：
  python -X utf8 -B research-v2/quiz/blind/make_blind50.py [--seed 20261226]
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RV2 = HERE.parents[1]
REPO = RV2.parent
PSF = REPO / "platform_stand_follow_20261225"

if str(PSF) not in sys.path:
    sys.path.insert(0, str(PSF))
import local_data as LD  # noqa: E402

OUT_IMG_DIR = HERE / "blind50"
ANSWERS_OUT = HERE / "answers50.json"
TRAINER_HTML = HERE / "blind50_trainer.html"
DETAIL_CSV = RV2 / "results" / "signal_reference_v2_detail.csv"
OLD_ANSWERS = HERE / "answers.json"


def load_old_seen_keys() -> set[tuple[str, str]]:
    if not OLD_ANSWERS.is_file():
        return set()
    try:
        obj = json.loads(OLD_ANSWERS.read_text(encoding="utf8"))
        return {(c["sym"], str(c["signal_date"])[:10]) for c in obj.get("cases", [])}
    except Exception:
        return set()


def render_case_chart(df: pd.DataFrame, end_idx: int, row: Any, case_num: int, out_path: Path) -> None:
    win = df.iloc[end_idx - 119:end_idx + 1].reset_index(drop=True)
    o = win["open"].values.astype(float)
    h = win["high"].values.astype(float)
    l = win["low"].values.astype(float)
    c = win["close"].values.astype(float)
    v = win["volume"].values.astype(float)

    # Normalize prices to confirmation-day close = 100.0 so absolute price cannot leak stock identity!
    scale = 100.0 / c[-1]
    o_s, h_s, l_s, c_s = o * scale, h * scale, l * scale, c * scale
    stop_s = 100.0 * (1.0 - float(row.stop_width))

    full_c = df["close"].values[:end_idx + 1].astype(float) * scale
    ma20 = pd.Series(full_c).rolling(20).mean().values[end_idx - 119:end_idx + 1]
    ma60 = pd.Series(full_c).rolling(60).mean().values[end_idx - 119:end_idx + 1]

    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(10.5, 6.2), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.06},
    )
    for j in range(120):
        up = c_s[j] >= o_s[j]
        col = "#c0392b" if up else "#1e8449"
        ax.plot([j, j], [l_s[j], h_s[j]], color=col, lw=0.85)
        ax.add_patch(Rectangle((j - 0.35, min(o_s[j], c_s[j])), 0.7, max(abs(c_s[j] - o_s[j]), 0.06), facecolor=col, edgecolor=col))
        axv.bar(j, v[j], width=0.7, color=col, alpha=0.72)

    for series, color, label in [(ma20, "#2563eb", "MA20"), (ma60, "#d97706", "MA60")]:
        xs = [j for j in range(120) if np.isfinite(series[j])]
        ax.plot(xs, series[xs], color=color, lw=1.3, label=label)

    ax.axhline(100.0, color="#7c3aed", ls="--", lw=1.2, label="确认价 (归一化=100)")
    ax.axhline(stop_s, color="#0f172a", ls=":", lw=1.5, label=f"失效位 ({stop_s:.1f}, 宽{float(row.stop_width)*100:.1f}%)")
    ax.annotate("确认日 T", xy=(119, 100.0), xytext=(103, 100.0 + (h_s.max() - l_s.min()) * 0.06),
                fontsize=9.5, color="#7c3aed", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.1))
    ax.set_title(f"盲测案例 #{case_num:02d}  |  形态：{row.form}  |  止损宽度：{float(row.stop_width)*100:.1f}%  （价格已归一化，隐藏代码与日期）",
                 fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.8, ncol=4, framealpha=0.92)
    ax.grid(alpha=0.22)
    axv.grid(alpha=0.22)
    axv.set_ylabel("成交量", fontsize=9)
    ticks = list(range(0, 120, 20)) + [119]
    axv.set_xticks(ticks)
    axv.set_xticklabels([f"T-{119-t}" if t < 119 else "T" for t in ticks], fontsize=8.5)
    axv.set_xlabel("距确认日交易日（右侧不显示任何未来K线）", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=125)
    plt.close(fig)


def build_trainer_html(cases: list[dict], seed: int) -> str:
    # Public metadata visible during blind test (NO sym, NO name, NO date, NO outcome!)
    pub_cases = [
        dict(case=c["case"], img=f"blind50/case{c['case']:02d}.png", form=c["form"],
             stop_width_pct=c["stop_width_pct"], rs_dd60_pct=c["rs_dd60_pct"])
        for c in cases
    ]
    # Obfuscated answers (decoded ONLY when user clicks Reveal)
    ans_b64 = base64.b64encode(json.dumps(cases, ensure_ascii=False).encode("utf-8")).decode("ascii")
    pub_json = json.dumps(pub_cases, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>50 笔主观盲测训练器 · Seed {seed}</title>
<style>
  * {{ box-sizing:border-box; }}
  body {{ font-family:"Microsoft YaHei",-apple-system,sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:18px; }}
  .wrap {{ max-width:1120px; margin:0 auto; }}
  .top {{ display:flex; justify-content:space-between; align-items:center; background:#0f172a; color:#fff; padding:14px 20px; border-radius:10px; margin-bottom:14px; flex-wrap:wrap; gap:10px; }}
  .top h1 {{ margin:0; font-size:18px; }}
  .progress {{ font-size:13px; color:#cbd5e1; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:16px; margin-bottom:14px; }}
  .chart {{ width:100%; border-radius:8px; border:1px solid #e2e8f0; display:block; }}
  .controls {{ display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-top:14px; }}
  button {{ border:1px solid #cbd5e1; background:#fff; padding:9px 16px; border-radius:8px; cursor:pointer; font-size:14px; font-weight:600; }}
  button:hover {{ background:#f1f5f9; }}
  button.buy.active {{ background:#16a34a; color:#fff; border-color:#16a34a; }}
  button.skip.active {{ background:#dc2626; color:#fff; border-color:#dc2626; }}
  button.watch.active {{ background:#d97706; color:#fff; border-color:#d97706; }}
  button.primary {{ background:#2563eb; color:#fff; border-color:#2563eb; }}
  button.primary:hover {{ background:#1d4ed8; }}
  .tags {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:10px; align-items:center; }}
  .tag-btn {{ padding:5px 11px; font-size:12.5px; font-weight:500; border-radius:999px; }}
  .tag-btn.active {{ background:#0f172a; color:#fff; border-color:#0f172a; }}
  .grid-nav {{ display:grid; grid-template-columns:repeat(25, 1fr); gap:4px; margin-top:12px; }}
  .dot {{ font-size:11px; text-align:center; padding:4px 0; border-radius:4px; cursor:pointer; background:#e2e8f0; color:#334155; }}
  .dot.cur {{ outline:2px solid #2563eb; font-weight:700; }}
  .dot.buy {{ background:#bbf7d0; color:#14532d; }}
  .dot.skip {{ background:#fecaca; color:#7f1d1d; }}
  .dot.watch {{ background:#fde68a; color:#78350f; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:10px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid #e2e8f0; text-align:left; }}
  th {{ background:#f1f5f9; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .pos {{ color:#15803d; font-weight:700; }}
  .neg {{ color:#b91c1c; font-weight:700; }}
  .hidden {{ display:none; }}
  .hint {{ font-size:12px; color:#64748b; margin-top:8px; }}
</style></head><body><div class="wrap">
  <div class="top">
    <div>
      <h1>三形态 50 笔主观盲测训练器（Seed {seed} · 2017后全新样本）</h1>
      <div class="progress" id="prog">已完成 0 / 50 笔 · 快捷键：1=买 2=不买 3=观察，←/→ 切题</div>
    </div>
    <div style="display:flex;gap:8px;">
      <button onclick="exportCSV()">导出记录CSV</button>
      <button class="primary" onclick="revealAll()">揭晓并评估主观价值</button>
      <button onclick="resetAll()">清空重做</button>
    </div>
  </div>

  <div class="card" id="quizBox">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <div id="caseMeta" style="font-weight:700;font-size:15px;"></div>
      <div style="display:flex;gap:8px;">
        <button onclick="go(-1)">← 上一题</button>
        <button onclick="go(1)">下一题 →</button>
      </div>
    </div>
    <img id="chartImg" class="chart" src="" alt="K线盲测图">
    <div class="controls">
      <span>你的决策：</span>
      <button class="buy" id="btnBuy" onclick="setDec('买')">1 · 买（入选）</button>
      <button class="skip" id="btnSkip" onclick="setDec('不买')">2 · 不买（放弃）</button>
      <button class="watch" id="btnWatch" onclick="setDec('观察')">3 · 观察</button>
      <input id="noteInp" placeholder="可选简短备注..." style="flex:1;min-width:160px;padding:8px 10px;border:1px solid #cbd5e1;border-radius:8px;font-size:13px;" oninput="setNote(this.value)">
    </div>
    <div class="tags" id="tagBar">
      <span style="font-size:13px;color:#475569;">理由标签（建议必选，用于统计哪类直觉有效）：</span>
    </div>
    <div class="grid-nav" id="navGrid"></div>
    <div class="hint">价格已按确认日收盘归一化为 100，完全隐藏代码、名称和日期；浏览器自动存档，随时可中断续做。</div>
  </div>

  <div class="card hidden" id="resultBox">
    <h2 style="margin-top:0;">主观挑选价值评估报告（已揭晓）</h2>
    <div id="summaryTables"></div>
    <h3>逐笔揭晓明细</h3>
    <div id="detailTable" style="max-height:520px;overflow:auto;"></div>
  </div>
</div>

<script>
const CASES = {pub_json};
const ANS_B64 = "{ans_b64}";
const TAGS = ["形态扎实","量能健康","底部/位置低","形态难看","量能凌乱","追高怕","止损太宽","均线压制","直觉跳过"];
const STORE_KEY = "pullback_blind50_seed_{seed}";
let state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");
let cur = 0;

function save() {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); }}

function renderTags() {{
  const bar = document.getElementById("tagBar");
  bar.querySelectorAll(".tag-btn").forEach(e => e.remove());
  const rec = state[CASES[cur].case] || {{}};
  TAGS.forEach(t => {{
    const b = document.createElement("button");
    b.className = "tag-btn" + (rec.tag === t ? " active" : "");
    b.textContent = t;
    b.onclick = () => {{ setField("tag", t); }};
    bar.appendChild(b);
  }});
}}

function setField(k, v) {{
  const id = CASES[cur].case;
  state[id] = Object.assign({{dec:"", tag:"", note:""}}, state[id] || {{}});
  state[id][k] = v;
  save();
  render();
}}
function setDec(d) {{ setField("dec", d); }}
function setNote(v) {{
  const id = CASES[cur].case;
  state[id] = Object.assign({{dec:"", tag:"", note:""}}, state[id] || {{}});
  state[id].note = v;
  save();
}}
function go(delta) {{ cur = (cur + delta + CASES.length) % CASES.length; render(); }}

function render() {{
  const c = CASES[cur];
  const rec = state[c.case] || {{}};
  document.getElementById("caseMeta").textContent =
    `第 ${{c.case}} / ${{CASES.length}} 题 · ${{c.form}} · 止损宽度 ${{c.stop_width_pct}}% · 相对强度距60日高 ${{c.rs_dd60_pct}}%`;
  document.getElementById("chartImg").src = c.img;
  document.getElementById("btnBuy").classList.toggle("active", rec.dec === "买");
  document.getElementById("btnSkip").classList.toggle("active", rec.dec === "不买");
  document.getElementById("btnWatch").classList.toggle("active", rec.dec === "观察");
  document.getElementById("noteInp").value = rec.note || "";
  renderTags();

  const done = Object.values(state).filter(x => x.dec).length;
  document.getElementById("prog").textContent = `已完成 ${{done}} / ${{CASES.length}} 笔 · 快捷键：1=买 2=不买 3=观察，←/→ 切题`;

  const grid = document.getElementById("navGrid");
  grid.innerHTML = "";
  CASES.forEach((item, idx) => {{
    const r = state[item.case] || {{}};
    const d = document.createElement("div");
    d.className = "dot" + (idx === cur ? " cur" : "") + (r.dec === "买" ? " buy" : r.dec === "不买" ? " skip" : r.dec === "观察" ? " watch" : "");
    d.textContent = item.case;
    d.onclick = () => {{ cur = idx; render(); }};
    grid.appendChild(d);
  }});
}}

function decodeAnswers() {{
  const bin = atob(ANS_B64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return JSON.parse(new TextDecoder("utf-8").decode(bytes));
}}

function statsOf(arr) {{
  if (!arr.length) return {{n:0, avgR:0, medR:0, win:0, tp10:0}};
  const rs = arr.map(x => x.r).sort((a,b)=>a-b);
  const avgR = rs.reduce((a,b)=>a+b,0)/rs.length;
  const medR = rs[Math.floor(rs.length/2)];
  const win = arr.filter(x => x.r > 0).length / arr.length * 100;
  const tp10 = arr.filter(x => x.outcome_60d === "先摸+10%").length / arr.length * 100;
  return {{n:arr.length, avgR, medR, win, tp10}};
}}

function fmtR(v) {{
  const cls = v > 0 ? "pos" : (v < 0 ? "neg" : "");
  return `<span class="${{cls}}">${{v >= 0 ? "+" : ""}}${{v.toFixed(2)}}R</span>`;
}}

function revealAll() {{
  const done = Object.values(state).filter(x => x.dec).length;
  if (done < CASES.length && !confirm(`目前只完成了 ${{done}}/${{CASES.length}} 笔，确定现在提前揭晓答案吗？`)) return;
  const ans = decodeAnswers();
  const rows = ans.map(a => Object.assign({{}}, a, state[a.case] || {{dec:"未填", tag:"未标", note:""}}));

  const allS = statsOf(rows);
  const buyS = statsOf(rows.filter(r => r.dec === "买"));
  const skipS = statsOf(rows.filter(r => r.dec === "不买"));
  const watchS = statsOf(rows.filter(r => r.dec === "观察"));
  const alphaVsAll = buyS.n ? (buyS.avgR - allS.avgR) : 0;
  const alphaVsSkip = (buyS.n && skipS.n) ? (buyS.avgR - skipS.avgR) : 0;

  let html = `<p><b>核心结论（主观挑选是否加分）：</b>你选中「买」(${{buyS.n}}笔) 平均 ${{fmtR(buyS.avgR)}} vs 系统全选(50笔) ${{fmtR(allS.avgR)}} → <b>主观超额 ${{fmtR(alphaVsAll)}}</b>；选中 vs 放弃差值 <b>${{fmtR(alphaVsSkip)}}</b>。</p>`;
  html += `<table><thead><tr><th>分组</th><th class='num'>笔数</th><th class='num'>平均R</th><th class='num'>中位R</th><th class='num'>R&gt;0胜率</th><th class='num'>先摸+10%</th></tr></thead><tbody>`;
  [["系统全选（基准）", allS], ["人工选中（买）", buyS], ["人工放弃（不买）", skipS], ["人工观察", watchS]].forEach(([lb, st]) => {{
    html += `<tr><td><b>${{lb}}</b></td><td class='num'>${{st.n}}</td><td class='num'>${{fmtR(st.avgR)}}</td><td class='num'>${{fmtR(st.medR)}}</td><td class='num'>${{st.win.toFixed(1)}}%</td><td class='num'>${{st.tp10.toFixed(1)}}%</td></tr>`;
  }});
  html += `</tbody></table>`;

  // By reason tag
  const tagSet = [...new Set(rows.map(r => r.tag || "未标"))];
  html += `<h3>按理由标签统计（识别有效直觉 vs 反向直觉）</h3><table><thead><tr><th>理由标签</th><th class='num'>笔数</th><th class='num'>主要决策</th><th class='num'>实际平均R</th><th class='num'>先摸+10%</th></tr></thead><tbody>`;
  tagSet.forEach(tg => {{
    const sub = rows.filter(r => (r.tag || "未标") === tg);
    const st = statsOf(sub);
    const maj = ["买","不买","观察","未填"].sort((a,b)=>sub.filter(x=>x.dec===b).length - sub.filter(x=>x.dec===a).length)[0];
    html += `<tr><td>${{tg}}</td><td class='num'>${{st.n}}</td><td class='num'>${{maj}}</td><td class='num'>${{fmtR(st.avgR)}}</td><td class='num'>${{st.tp10.toFixed(1)}}%</td></tr>`;
  }});
  html += `</tbody></table>`;

  // By pattern
  html += `<h3>按三形态拆解（买 vs 不买）</h3><table><thead><tr><th>形态</th><th class='num'>全选均R</th><th class='num'>买(笔/均R)</th><th class='num'>不买(笔/均R)</th></tr></thead><tbody>`;
  ["平台均衡","VCP严格","trough长底部"].forEach(fm => {{
    const sAll = statsOf(rows.filter(r => r.form === fm));
    const sB = statsOf(rows.filter(r => r.form === fm && r.dec === "买"));
    const sS = statsOf(rows.filter(r => r.form === fm && r.dec === "不买"));
    html += `<tr><td>${{fm}}</td><td class='num'>${{fmtR(sAll.avgR)}} (${{sAll.n}})</td><td class='num'>${{sB.n}} / ${{fmtR(sB.avgR)}}</td><td class='num'>${{sS.n}} / ${{fmtR(sS.avgR)}}</td></tr>`;
  }});
  html += `</tbody></table>`;
  document.getElementById("summaryTables").innerHTML = html;

  let dt = `<table><thead><tr><th>#</th><th>形态</th><th>代码/名称</th><th>信号日</th><th>决策</th><th>标签</th><th class='num'>实际R</th><th>60日结局</th><th class='num'>MFE60</th><th class='num'>MAE60</th></tr></thead><tbody>`;
  rows.forEach(r => {{
    dt += `<tr><td>${{r.case}}</td><td>${{r.form}}</td><td>${{r.sym}} ${{r.name}}</td><td>${{r.signal_date}}</td><td><b>${{r.dec}}</b></td><td>${{r.tag||""}}</td><td class='num'>${{fmtR(r.r)}}</td><td>${{r.outcome_60d}}</td><td class='num'>+${{r.mfe60_pct}}%</td><td class='num'>${{r.mae60_pct}}%</td></tr>`;
  }});
  dt += `</tbody></table>`;
  document.getElementById("detailTable").innerHTML = dt;
  document.getElementById("resultBox").classList.remove("hidden");
  document.getElementById("resultBox").scrollIntoView({{behavior:"smooth"}});
}}

function exportCSV() {{
  const ans = decodeAnswers();
  const lines = ["case,form,sym,name,signal_date,decision,reason_tag,note,r,outcome_60d,mfe60_pct,mae60_pct"];
  ans.forEach(a => {{
    const r = state[a.case] || {{dec:"", tag:"", note:""}};
    lines.push([a.case,a.form,a.sym,a.name,a.signal_date,r.dec,r.tag,(r.note||"").replace(/,/g," "),a.r,a.outcome_60d,a.mfe60_pct,a.mae60_pct].join(","));
  }});
  const blob = new Blob(["\\uFEFF" + lines.join("\\n")], {{type:"text/csv;charset=utf-8;"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "blind50_decisions_seed{seed}.csv";
  a.click();
}}

function resetAll() {{
  if (!confirm("确定清空全部 50 题记录重新作答？")) return;
  state = {{}};
  save();
  document.getElementById("resultBox").classList.add("hidden");
  render();
}}

document.addEventListener("keydown", e => {{
  if (document.activeElement && document.activeElement.tagName === "INPUT") return;
  if (e.key === "1") setDec("买");
  else if (e.key === "2") setDec("不买");
  else if (e.key === "3") setDec("观察");
  else if (e.key === "ArrowLeft") go(-1);
  else if (e.key === "ArrowRight") go(1);
}});

render();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description="生成 50 笔主观盲测图与交互打分网页")
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    LD.setup_cjk_font()
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DETAIL_CSV)
    d = d[d["date"] >= "2017-01-01"].copy()
    old_seen = load_old_seen_keys()
    d = d[~d.apply(lambda r: (r["sym"], str(r["date"])[:10]) in old_seen, axis=1)].copy()
    names = LD.load_names()

    rng = np.random.default_rng(args.seed)
    targets = [("平台均衡", 20), ("VCP严格", 15), ("trough长底部", 15)]
    df_cache: dict[str, pd.DataFrame | None] = {}
    selected = []

    for form, need in targets:
        pool = d[d["form"] == form].copy()
        perm = rng.permutation(len(pool))
        got = 0
        for idx in perm:
            row = pool.iloc[int(idx)]
            sym = row["sym"]
            if sym not in df_cache:
                df_cache[sym] = LD.load_qfq_df(sym, min_bars=130)
            df = df_cache[sym]
            if df is None:
                continue
            sig = pd.Timestamp(row["date"]).normalize()
            pos = df.index[df["date"] == sig]
            if len(pos) == 0 or int(pos[0]) < 119:
                continue
            selected.append((row, int(pos[0])))
            got += 1
            if got >= need:
                break
        if got < need:
            raise RuntimeError(f"{form} 可用样本不足: {got}/{need}")

    # Shuffle order across all 50 cases
    order = rng.permutation(len(selected))
    answers = []
    for i, oi in enumerate(order, 1):
        row, end_idx = selected[int(oi)]
        df = df_cache[row["sym"]]
        render_case_chart(df, end_idx, row, i, OUT_IMG_DIR / f"case{i:02d}.png")
        outcome = {"tp": "先摸+10%", "sl": "先摸止损", "neither": "60日内两者都未摸到"}.get(str(row["tp10_outcome"]), str(row["tp10_outcome"]))
        answers.append(dict(
            case=i, sym=row["sym"], name=names.get(row["sym"], "?"),
            form=row["form"], signal_date=str(row["date"])[:10],
            ref=round(float(row["ref"]), 2), stop=round(float(row["stop"]), 2),
            stop_width_pct=round(float(row["stop_width"]) * 100, 1),
            rs_dd60_pct=round(float(row["rs_dd60"]) * 100, 1) if pd.notna(row["rs_dd60"]) else None,
            outcome_60d=outcome, r=round(float(row["r"]), 2),
            mfe60_pct=round(float(row["mfe60"]) * 100, 1),
            mae60_pct=round(float(row["mae60"]) * 100, 1),
            close60_pct=round(float(row["close60"]) * 100, 1),
        ))

    ANSWERS_OUT.write_text(json.dumps(dict(seed=args.seed, n=len(answers), cases=answers), ensure_ascii=False, indent=2), encoding="utf8")
    TRAINER_HTML.write_text(build_trainer_html(answers, args.seed), encoding="utf8")
    print(f"blind50 generated: {len(answers)} cases | images={OUT_IMG_DIR} | trainer={TRAINER_HTML}", flush=True)


if __name__ == "__main__":
    main()
