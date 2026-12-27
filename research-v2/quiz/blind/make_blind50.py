#!/usr/bin/env python3
"""50 笔主观盲测题库与真盲测打分器生成器（零答案明文泄漏版）。

安全与防偷看设计：
  1. blind50_trainer.html 内 **零答案数据**（无 Base64 答案、无代码/名称/日期/R/结局），
     即使打开浏览器开发者工具或查看源码也无法偷看任何一题结果；
  2. 答案经 PBKDF2-HMAC-SHA256 + SHA256-CTR + HMAC-SHA256 加密封存于本地忽略目录
     `blind50/.answers50_sealed.json`（不入 GitHub，不留明文 answers50.json）；
  3. 用户在网页端独立完成 50 题（强制带每题时间戳与理由标签）→ 导出纯决策 CSV
     → 运行 `grade_blind50.py --decisions <csv>`（默认拒绝未满 50 题提前揭晓）解封评分。

用法：
  python -X utf8 -B research-v2/quiz/blind/make_blind50.py [--seed 20261226] [--no-charts] [--passphrase <pwd>]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import math
import secrets
import sys
from pathlib import Path
from typing import Any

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
SEALED_ANS_OUT = OUT_IMG_DIR / ".answers50_sealed.json"
SEAL_KEY_FILE = OUT_IMG_DIR / ".seal_key"
LEGACY_PLAIN_ANS = HERE / "answers50.json"
TRAINER_HTML = HERE / "blind50_trainer.html"
DETAIL_CSV = RV2 / "results" / "signal_reference_v2_detail.csv"
OLD_ANSWERS = HERE / "answers.json"

PBKDF2_ITERS = 200_000


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < length:
        out.extend(hashlib.sha256(enc_key + nonce + ctr.to_bytes(4, "big")).digest())
        ctr += 1
    return bytes(out[:length])


def seal_answers_payload(payload: dict[str, Any], passphrase: str) -> dict[str, Any]:
    """Encrypt & HMAC-authenticate JSON answer payload using pure Python stdlib crypto."""
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, PBKDF2_ITERS, dklen=64)
    enc_key, mac_key = dk[:32], dk[32:]
    pt = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ks = _keystream(enc_key, nonce, len(pt))
    ct = bytes(a ^ b for a, b in zip(pt, ks))
    tag = hmac.new(mac_key, salt + nonce + ct, hashlib.sha256).hexdigest()
    return dict(
        version=2,
        cipher="PBKDF2-HMAC-SHA256+SHA256-CTR+HMAC-SHA256",
        iterations=PBKDF2_ITERS,
        seed=payload.get("seed"),
        n=payload.get("n"),
        salt_b64=base64.b64encode(salt).decode("ascii"),
        nonce_b64=base64.b64encode(nonce).decode("ascii"),
        ciphertext_b64=base64.b64encode(ct).decode("ascii"),
        hmac_sha256=tag,
    )


def unseal_answers_payload(sealed: dict[str, Any], passphrase: str) -> dict[str, Any]:
    """Verify HMAC tag and decrypt sealed answer payload (raises ValueError on wrong key/tamper)."""
    salt = base64.b64decode(sealed["salt_b64"])
    nonce = base64.b64decode(sealed["nonce_b64"])
    ct = base64.b64decode(sealed["ciphertext_b64"])
    iters = int(sealed.get("iterations", PBKDF2_ITERS))
    dk = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, iters, dklen=64)
    enc_key, mac_key = dk[:32], dk[32:]
    expected_tag = hmac.new(mac_key, salt + nonce + ct, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_tag, str(sealed.get("hmac_sha256", ""))):
        raise ValueError("答案封包口令错误或封包已被篡改（HMAC 校验失败）")
    ks = _keystream(enc_key, nonce, len(ct))
    pt = bytes(a ^ b for a, b in zip(ct, ks))
    return json.loads(pt.decode("utf-8"))


def load_old_seen_keys() -> set[tuple[str, str]]:
    if not OLD_ANSWERS.is_file():
        return set()
    obj = json.loads(OLD_ANSWERS.read_text(encoding="utf8"))
    return {(c["sym"], str(c["signal_date"])[:10]) for c in obj.get("cases", [])}


def render_case_chart(df: pd.DataFrame, end_idx: int, row: Any, case_num: int, out_path: Path) -> None:
    win = df.iloc[end_idx - 119:end_idx + 1].reset_index(drop=True)
    o = win["open"].values.astype(float)
    h = win["high"].values.astype(float)
    l = win["low"].values.astype(float)
    c = win["close"].values.astype(float)
    v = win["volume"].values.astype(float)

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
    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.09)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def compute_pool_power_profile(r_vals: np.ndarray | list[float] | None = None,
                               n_cases: int = 50) -> dict[str, Any]:
    """Compute transparent statistical power & MDE profile from aggregate 2017+ pool variance (zero answer leakage)."""
    if r_vals is not None and len(r_vals) >= 10:
        arr = np.asarray(r_vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        n_pool = int(len(arr))
        sd_r = float(np.std(arr, ddof=1))
        win_p = float(np.mean(arr > 0))
    else:
        n_pool, sd_r, win_p = 685, 2.181, 0.442

    n_arm = max(1, n_cases // 2)
    z_a1, z_a2, z_b = 1.6449, 1.9600, 0.8416
    se_diff_r = sd_r * math.sqrt(2.0 / n_arm)
    mde_r_1s = (z_a1 + z_b) * se_diff_r
    mde_r_2s = (z_a2 + z_b) * se_diff_r
    se_diff_p = math.sqrt(2.0 * win_p * (1.0 - win_p) / n_arm)
    mde_win_1s_pp = (z_a1 + z_b) * se_diff_p * 100.0
    mde_win_2s_pp = (z_a2 + z_b) * se_diff_p * 100.0
    mde_bin_1s_pp = (z_a1 + z_b) * math.sqrt(0.25 / max(1, n_cases)) * 100.0
    power_030r_pct = _norm_cdf(0.30 / se_diff_r - z_a1) * 100.0 if se_diff_r > 0 else 0.0
    power_050r_pct = _norm_cdf(0.50 / se_diff_r - z_a1) * 100.0 if se_diff_r > 0 else 0.0
    req_n_050r = int(math.ceil(2.0 * ((z_a2 + z_b) ** 2) * (2.0 * sd_r ** 2) / (0.50 ** 2)))
    req_n_030r = int(math.ceil(2.0 * ((z_a2 + z_b) ** 2) * (2.0 * sd_r ** 2) / (0.30 ** 2)))
    return dict(
        n_cases=n_cases,
        n_pool=n_pool,
        sd_r=round(sd_r, 3),
        win_p=round(win_p, 3),
        se_diff_r=round(se_diff_r, 3),
        mde_r_1s=round(mde_r_1s, 2),
        mde_r_2s=round(mde_r_2s, 2),
        mde_win_1s_pp=round(mde_win_1s_pp, 1),
        mde_win_2s_pp=round(mde_win_2s_pp, 1),
        mde_bin_1s_pp=round(mde_bin_1s_pp, 1),
        power_030r_pct=round(power_030r_pct, 1),
        power_050r_pct=round(power_050r_pct, 1),
        req_n_050r=req_n_050r,
        req_n_030r=req_n_030r,
    )


def build_trainer_html(cases: list[dict[str, Any]], seed: int,
                       power_profile: dict[str, Any] | None = None) -> str:
    """Build strictly ZERO-ANSWER blind trainer HTML (impossible to peek via source or DevTools)."""
    pp = power_profile or compute_pool_power_profile(None, n_cases=len(cases) or 50)
    pub_cases = [
        dict(case=c["case"], img=f"blind50/case{c['case']:02d}.png", form=c["form"],
             stop_width_pct=c["stop_width_pct"], rs_dd60_pct=c["rs_dd60_pct"])
        for c in cases
    ]
    pub_json = json.dumps(pub_cases, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>50 笔主观真盲测训练器 · Seed {seed}</title>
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
  .hint {{ font-size:12px; color:#475569; margin-top:10px; background:#f8fafc; padding:10px 12px; border-radius:6px; line-height:1.6; }}
  code {{ background:#e2e8f0; padding:1px 5px; border-radius:4px; font-size:12px; }}
</style></head><body><div class="wrap">
  <div class="top">
    <div>
      <h1>三形态 50 笔主观真盲测训练器（Seed {seed} · 网页零答案防偷看版）</h1>
      <div class="progress" id="prog">已完成 0 / 50 笔 · 快捷键：1=买 2=不买 3=观察，←/→ 切题</div>
    </div>
    <div style="display:flex;gap:8px;">
      <button class="primary" onclick="exportDecisionsCSV()">完成并导出决策CSV（去评分）</button>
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
      <span style="font-size:13px;color:#475569;">理由标签（必选，用于评分时归因哪类直觉有效）：</span>
    </div>
    <div class="grid-nav" id="navGrid"></div>
    <div class="hint">
      <b>真盲测防偷看机制</b>：本网页<b>不包含任何答案、股票代码、名称、日期或涨跌结局</b>（即使查看网页源码或 F12 也无答案可看）。答案已加密封存于本地 <code>blind50/.answers50_sealed.json</code>。<br>
      做完 50 题后点击右上角「导出决策CSV」，然后在仓库根目录运行以下命令解封并生成评分报告：<br>
      <code>python -X utf8 -B research-v2/quiz/blind/grade_blind50.py --decisions blind50_my_decisions_seed{seed}.csv</code>
    </div>
    <div class="hint" style="background:#fffbeb;border-left:4px solid #d97706;color:#78350f;">
      <b>📊 统计功效与样本量说明（N={pp['n_cases']} 仅作粗筛/排雷，非正 Alpha 充分统计证明）</b>：<br>
      • 三形态单笔 R 分布强右偏高方差（2017+ 全样本池 N={pp['n_pool']}，单笔标准差 <b>σ={pp['sd_r']:.2f}R</b>）；按 25买 vs 25不买 估算，两组均 R 差值标准误约 <b>SE={pp['se_diff_r']:.2f}R</b>。<br>
      • 在 <b>80% 统计功效（α=0.05）</b>下，50 题的最小可检测效应（MDE）高达 <b>+{pp['mde_r_1s']:.2f}R（单侧）/ +{pp['mde_r_2s']:.2f}R（双侧）</b>，胜率差 MDE 约 <b>{pp['mde_win_1s_pp']:.1f}~{pp['mde_win_2s_pp']:.1f} 个百分点</b>（单组 50 题二项胜率检验对 50% 基准的单侧 MDE 亦为 +{pp['mde_bin_1s_pp']:.1f}pp，需 ≥32/50 才达单侧 p&lt;0.05）。<br>
      • 对温和真实优势（+0.30R / +0.50R），N=50 的单侧检出功效仅约 <b>{pp['power_030r_pct']:.1f}% / {pp['power_050r_pct']:.1f}%</b>；要以 80% 双侧功效稳定检出 +0.50R / +0.30R 分别需要约 <b>{pp['req_n_050r']} / {pp['req_n_030r']} 笔</b>样本。<br>
      • <b>使用定位</b>：50 笔盲测用于<b>排雷（及时发现明显负 Alpha 或无效直觉标签）与流程校准</b>；即便盲测跑出正超额，也<b>不可单独宣称已证实主观正 Alpha</b>，评分报告将同步给出置换检验 p 值、95% 置信区间与 MDE，最终以实盘前瞻账累计结果为准。
    </div>
  </div>
</div>

<script>
const CASES = {pub_json};
const TAGS = ["形态扎实","量能健康","底部/位置低","形态难看","量能凌乱","追高怕","止损太宽","均线压制","直觉跳过"];
const STORE_KEY = "pullback_blind50_v2_seed_{seed}";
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
  state[id] = Object.assign({{dec:"", tag:"", note:"", decided_at:""}}, state[id] || {{}});
  state[id][k] = v;
  state[id].decided_at = new Date().toISOString();
  save();
  render();
}}
function setDec(d) {{ setField("dec", d); }}
function setNote(v) {{
  const id = CASES[cur].case;
  state[id] = Object.assign({{dec:"", tag:"", note:"", decided_at:""}}, state[id] || {{}});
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
  const tagged = Object.values(state).filter(x => x.dec && x.tag).length;
  document.getElementById("prog").textContent = `已完成 ${{done}} / ${{CASES.length}} 笔（已选理由标签 ${{tagged}} 笔）· 快捷键：1=买 2=不买 3=观察，←/→ 切题`;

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

function exportDecisionsCSV() {{
  const done = Object.values(state).filter(x => x.dec).length;
  if (done < CASES.length && !confirm(`当前仅完成 ${{done}} / ${{CASES.length}} 笔（评分脚本默认要求满 50 笔才解封答案）。仍要导出当前进度吗？`)) return;
  const lines = ["case,form,decision,reason_tag,note,decided_at"];
  CASES.forEach(c => {{
    const r = state[c.case] || {{dec:"", tag:"", note:"", decided_at:""}};
    lines.push([c.case, c.form, r.dec, r.tag, (r.note||"").replace(/[,\\r\\n]+/g," "), r.decided_at || ""].join(","));
  }});
  const blob = new Blob(["\\uFEFF" + lines.join("\\n")], {{type:"text/csv;charset=utf-8;"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "blind50_my_decisions_seed{seed}.csv";
  a.click();
}}

function resetAll() {{
  if (!confirm("确定清空全部 50 题记录重新作答？")) return;
  state = {{}};
  save();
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


def _select_cases_for_seed(d_pool: pd.DataFrame, seed: int, df_cache: dict[str, pd.DataFrame | None]) -> list[tuple[Any, int]]:
    rng = np.random.default_rng(seed)
    targets = [("平台均衡", 20), ("VCP严格", 15), ("trough长底部", 15)]
    selected = []
    for form, need in targets:
        pool = d_pool[d_pool["form"] == form].copy()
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
    return selected


def main():
    ap = argparse.ArgumentParser(description="生成 50 笔全新未污染真盲测图、零答案网页与加密答案封包")
    ap.add_argument("--seed", type=int, default=20261227, help="全新随机种子（默认 20261227，避开已污染旧种子 20261226）")
    ap.add_argument("--exclude-seeds", default="20261226", help="逗号分隔的已泄露旧种子列表，其抽中题目将被彻底排除")
    ap.add_argument("--no-charts", action="store_true", help="跳过重画已存在的 50 张 PNG")
    ap.add_argument("--passphrase", default=None, help="自定义封包口令（缺省自动生成本地随机密钥存于 blind50/.seal_key）")
    args = ap.parse_args()

    LD.setup_cjk_font()
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DETAIL_CSV)
    d = d[d["date"] >= "2017-01-01"].copy()
    old_seen = load_old_seen_keys()
    d_after_old = d[~d.apply(lambda r: (r["sym"], str(r["date"])[:10]) in old_seen, axis=1)].copy()
    names = LD.load_names()

    df_cache: dict[str, pd.DataFrame | None] = {}
    spoiled_keys: set[tuple[str, str]] = set()
    for ex_s in [s.strip() for s in str(args.exclude_seeds or "").split(",") if s.strip()]:
        ex_seed = int(ex_s)
        if ex_seed == args.seed:
            continue
        prev_sel = _select_cases_for_seed(d_after_old, ex_seed, df_cache)
        for row, _ in prev_sel:
            spoiled_keys.add((row["sym"], str(row["date"])[:10]))

    d_clean = d_after_old[~d_after_old.apply(lambda r: (r["sym"], str(r["date"])[:10]) in spoiled_keys, axis=1)].copy()
    selected = _select_cases_for_seed(d_clean, args.seed, df_cache)
    rng = np.random.default_rng(args.seed + 1000)

    order = rng.permutation(len(selected))
    answers = []
    for i, oi in enumerate(order, 1):
        row, end_idx = selected[int(oi)]
        df = df_cache[row["sym"]]
        img_path = OUT_IMG_DIR / f"case{i:02d}.png"
        if not (args.no_charts and img_path.is_file()):
            render_case_chart(df, end_idx, row, i, img_path)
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

    if args.passphrase:
        pwd = args.passphrase
    else:
        pwd = secrets.token_urlsafe(24)
        SEAL_KEY_FILE.write_text(pwd, encoding="utf8")

    power_profile = compute_pool_power_profile(d["r"].dropna().values, n_cases=len(answers))
    sealed = seal_answers_payload(dict(seed=args.seed, n=len(answers), excluded_spoiled=len(spoiled_keys), cases=answers), pwd)
    SEALED_ANS_OUT.write_text(json.dumps(sealed, ensure_ascii=False, indent=2), encoding="utf8")
    TRAINER_HTML.write_text(build_trainer_html(answers, args.seed, power_profile=power_profile), encoding="utf8")

    if LEGACY_PLAIN_ANS.is_file():
        LEGACY_PLAIN_ANS.unlink()

    new_keys = {(c["sym"], c["signal_date"]) for c in answers}
    print(
        f"blind50 generated (fresh seed={args.seed}, excluded_old={len(old_seen)}, excluded_spoiled={len(spoiled_keys)}, "
        f"overlap_spoiled={len(new_keys & spoiled_keys)}): {len(answers)} cases | trainer={TRAINER_HTML}",
        flush=True,
    )


if __name__ == "__main__":
    main()
