#!/usr/bin/env python3
"""50 笔主观盲测解封评分工具（默认要求答满 50 题后才解封答案，防止提前偷看）。

用法：
  python -X utf8 -B research-v2/quiz/blind/grade_blind50.py --decisions blind50_my_decisions_seed20261226.csv
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import make_blind50 as MB  # noqa: E402


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return dict(n=0, avg_r=0.0, med_r=0.0, win_pct=0.0, tp10_pct=0.0)
    rs = sorted(float(r["r"]) for r in rows)
    n = len(rs)
    return dict(
        n=n,
        avg_r=sum(rs) / n,
        med_r=rs[n // 2],
        win_pct=sum(1 for x in rs if x > 0) / n * 100.0,
        tp10_pct=sum(1 for r in rows if r["outcome_60d"] == "先摸+10%") / n * 100.0,
    )


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def compute_grade_significance(buy_rs: list[float], skip_rs: list[float], all_rs: list[float],
                               n_perm: int = 5000, seed: int = 42) -> dict[str, Any]:
    """Compute exact-style permutation p-values, Welch 95% CI, MDE (80% power), and power warning."""
    nb, ns = len(buy_rs), len(skip_rs)
    n_tot = len(all_rs)
    sd_pool = float(np.std(all_rs, ddof=1)) if n_tot >= 2 else 2.181
    z_a1, z_a2, z_b = 1.6449, 1.9600, 0.8416
    req_n_050r = int(math.ceil(2.0 * ((z_a2 + z_b) ** 2) * (2.0 * sd_pool ** 2) / (0.50 ** 2))) if sd_pool > 0 else 0
    req_n_030r = int(math.ceil(2.0 * ((z_a2 + z_b) ** 2) * (2.0 * sd_pool ** 2) / (0.30 ** 2))) if sd_pool > 0 else 0

    if nb < 2 or ns < 2:
        return dict(
            testable=False,
            n_buy=nb,
            n_skip=ns,
            sd_pool=round(sd_pool, 3),
            obs_diff=0.0,
            se_diff=None,
            ci95_low=None,
            ci95_high=None,
            p_perm_one_sided=None,
            p_perm_two_sided=None,
            mde_r_one_sided=None,
            mde_r_two_sided=None,
            power_at_030r_pct=None,
            power_at_050r_pct=None,
            req_n_050r=req_n_050r,
            req_n_030r=req_n_030r,
            verdict="样本分组过小（买或放弃 < 2 笔），无法进行显著性检验",
        )

    b_arr = np.asarray(buy_rs, dtype=float)
    s_arr = np.asarray(skip_rs, dtype=float)
    obs_diff = float(b_arr.mean() - s_arr.mean())
    se_welch = math.sqrt(float(np.var(b_arr, ddof=1)) / nb + float(np.var(s_arr, ddof=1)) / ns)
    se_pool = sd_pool * math.sqrt(1.0 / nb + 1.0 / ns)

    # Deterministic permutation test on (buy + skip) pool (valid under fat-tailed right-skewed R!)
    comb = np.concatenate([b_arr, s_arr])
    total_sum = float(comb.sum())
    rng = np.random.default_rng(seed)
    ge_1s = 0
    ge_2s = 0
    for _ in range(n_perm):
        perm = rng.permutation(comb)
        b_mean = float(perm[:nb].mean())
        s_mean = (total_sum - b_mean * nb) / ns
        d = b_mean - s_mean
        if d >= obs_diff - 1e-12:
            ge_1s += 1
        if abs(d) >= abs(obs_diff) - 1e-12:
            ge_2s += 1
    p_1s = (ge_1s + 1.0) / (n_perm + 1.0)
    p_2s = (ge_2s + 1.0) / (n_perm + 1.0)

    mde_1s = (z_a1 + z_b) * se_pool
    mde_2s = (z_a2 + z_b) * se_pool
    pwr_030 = _norm_cdf(0.30 / se_pool - z_a1) * 100.0 if se_pool > 0 else 0.0
    pwr_050 = _norm_cdf(0.50 / se_pool - z_a1) * 100.0 if se_pool > 0 else 0.0

    if nb < 5 or ns < 5:
        verdict = f"样本偏斜严重（买 {nb} 笔 / 放弃 {ns} 笔），功效极低，仅作定性参考"
    elif obs_diff > 0 and p_1s < 0.05:
        verdict = "买组显著优于放弃组（单侧置换 p<0.05），但 N=50 强右偏易受个别大赢家驱动，仍须以实盘前瞻账复核"
    elif obs_diff < 0 and p_2s < 0.05:
        verdict = "⚠️ 主观挑选显著拖累收益（双侧置换 p<0.05），建议收缩主观干预、以系统过滤为主"
    else:
        verdict = (
            f"统计不显著（单侧置换 p={p_1s:.3f}，80%功效单侧MDE={mde_1s:.2f}R）；"
            "当前差值在随机波动范围内，不可据此认定主观正Alpha，仅作排雷/直觉标签参考"
        )

    return dict(
        testable=True,
        n_buy=nb,
        n_skip=ns,
        sd_pool=round(sd_pool, 3),
        obs_diff=round(obs_diff, 4),
        se_diff=round(se_welch, 3),
        ci95_low=round(obs_diff - z_a2 * se_welch, 2),
        ci95_high=round(obs_diff + z_a2 * se_welch, 2),
        p_perm_one_sided=round(p_1s, 4),
        p_perm_two_sided=round(p_2s, 4),
        mde_r_one_sided=round(mde_1s, 2),
        mde_r_two_sided=round(mde_2s, 2),
        power_at_030r_pct=round(pwr_030, 1),
        power_at_050r_pct=round(pwr_050, 1),
        req_n_050r=req_n_050r,
        req_n_030r=req_n_030r,
        verdict=verdict,
    )


def grade_decisions(decisions_csv: Path, sealed_path: Path = MB.SEALED_ANS_OUT,
                    passphrase: str | None = None, key_file: Path = MB.SEAL_KEY_FILE,
                    allow_partial: bool = False) -> dict[str, Any]:
    if not decisions_csv.is_file():
        raise FileNotFoundError(f"未找到盲测决策文件: {decisions_csv}")
    with decisions_csv.open("r", encoding="utf-8-sig", newline="") as f:
        dec_rows = list(csv.DictReader(f))
    dec_by_case = {int(r["case"]): r for r in dec_rows if str(r.get("case", "")).strip().isdigit()}
    answered = [r for r in dec_by_case.values() if str(r.get("decision", "")).strip() in ("买", "不买", "观察")]

    sealed = json.loads(sealed_path.read_text(encoding="utf8"))
    total_n = int(sealed.get("n", 50))
    if not allow_partial and len(answered) < total_n:
        raise ValueError(
            f"当前仅作答 {len(answered)}/{total_n} 题，拒绝提前解封答案！"
            "请先在 blind50_trainer.html 完成全部题目后再评分（若确需部分评分请显式加 --allow-partial）。"
        )

    pwd = passphrase
    if not pwd:
        if not key_file.is_file():
            raise ValueError("未提供 --passphrase 且本地未找到 .seal_key，无法解封答案。")
        pwd = key_file.read_text(encoding="utf8").strip()

    unsealed = MB.unseal_answers_payload(sealed, pwd)
    cases = unsealed["cases"]
    merged = []
    for c in cases:
        d = dec_by_case.get(int(c["case"]), {})
        merged.append(dict(
            c,
            decision=str(d.get("decision", "")).strip() or "未填",
            reason_tag=str(d.get("reason_tag", "")).strip() or "未标",
            note=str(d.get("note", "")).strip(),
            decided_at=str(d.get("decided_at", "")).strip(),
        ))

    s_all = _stats(merged)
    buy_rows = [r for r in merged if r["decision"] == "买"]
    skip_rows = [r for r in merged if r["decision"] == "不买"]
    s_buy = _stats(buy_rows)
    s_skip = _stats(skip_rows)
    s_watch = _stats([r for r in merged if r["decision"] == "观察"])
    alpha_vs_all = (s_buy["avg_r"] - s_all["avg_r"]) if s_buy["n"] else 0.0
    alpha_vs_skip = (s_buy["avg_r"] - s_skip["avg_r"]) if (s_buy["n"] and s_skip["n"]) else 0.0
    significance = compute_grade_significance(
        [float(r["r"]) for r in buy_rows],
        [float(r["r"]) for r in skip_rows],
        [float(r["r"]) for r in merged],
    )

    by_tag = {}
    for tg in sorted({r["reason_tag"] for r in merged}):
        sub = [r for r in merged if r["reason_tag"] == tg]
        maj = max(["买", "不买", "观察", "未填"], key=lambda k: sum(1 for x in sub if x["decision"] == k))
        by_tag[tg] = dict(_stats(sub), major_decision=maj)

    by_form = {}
    for fm in ("平台均衡", "VCP严格", "trough长底部"):
        by_form[fm] = dict(
            all=_stats([r for r in merged if r["form"] == fm]),
            buy=_stats([r for r in merged if r["form"] == fm and r["decision"] == "买"]),
            skip=_stats([r for r in merged if r["form"] == fm and r["decision"] == "不买"]),
        )

    return dict(
        seed=unsealed.get("seed"),
        total=len(merged),
        answered=len(answered),
        stats=dict(all=s_all, buy=s_buy, skip=s_skip, watch=s_watch),
        alpha_vs_all=round(alpha_vs_all, 4),
        alpha_vs_skip=round(alpha_vs_skip, 4),
        significance=significance,
        by_tag=by_tag,
        by_form=by_form,
        rows=merged,
    )


def write_grade_html(res: dict[str, Any], out_html: Path) -> None:
    st = res["stats"]
    rows_html = "".join(
        f"<tr><td>{r['case']}</td><td>{html.escape(r['form'])}</td><td><code>{html.escape(r['sym'])}</code> {html.escape(r['name'])}</td>"
        f"<td>{html.escape(r['signal_date'])}</td><td><b>{html.escape(r['decision'])}</b></td><td>{html.escape(r['reason_tag'])}</td>"
        f"<td style='text-align:right;'>{r['r']:+.2f}R</td><td>{html.escape(r['outcome_60d'])}</td></tr>"
        for r in res["rows"]
    )
    tag_html = "".join(
        f"<tr><td>{html.escape(tg)}</td><td style='text-align:right;'>{v['n']}</td><td>{html.escape(v['major_decision'])}</td>"
        f"<td style='text-align:right;'>{v['avg_r']:+.2f}R</td><td style='text-align:right;'>{v['tp10_pct']:.1f}%</td></tr>"
        for tg, v in res["by_tag"].items()
    )
    sig = res.get("significance") or {}
    if sig.get("testable"):
        sig_html = (
            f"<div style='margin:12px 0;padding:12px 14px;background:#fffbeb;border-left:4px solid #d97706;font-size:13px;line-height:1.6;'>"
            f"<b>📊 统计显著性与功效检验（买 {sig['n_buy']} 笔 vs 不买 {sig['n_skip']} 笔 · N={res['total']} 粗筛定位）</b><br>"
            f"• 均 R 差值：<b>{sig['obs_diff']:+.2f}R</b>（Welch SE={sig['se_diff']:.2f}R，95% CI [{sig['ci95_low']:+.2f}R, {sig['ci95_high']:+.2f}R]）<br>"
            f"• 置换检验（5,000次，适配强右偏分布）：单侧 p = <b>{sig['p_perm_one_sided']:.4f}</b> / 双侧 p = <b>{sig['p_perm_two_sided']:.4f}</b><br>"
            f"• 统计功效标注（池标准差 σ={sig['sd_pool']:.2f}R）：当前分组在 80% 功效（α=0.05）下最小可检测差值 <b>MDE = +{sig['mde_r_one_sided']:.2f}R（单侧）/ +{sig['mde_r_two_sided']:.2f}R（双侧）</b>；"
            f"检出 +0.30R / +0.50R 的单侧功效仅 <b>{sig['power_at_030r_pct']:.1f}% / {sig['power_at_050r_pct']:.1f}%</b>（80%双侧功效需约 {sig['req_n_030r']} / {sig['req_n_050r']} 笔）<br>"
            f"• <b>统计判定</b>：{html.escape(str(sig['verdict']))}</div>"
        )
    else:
        sig_html = (
            f"<div style='margin:12px 0;padding:12px 14px;background:#fffbeb;border-left:4px solid #d97706;font-size:13px;'>"
            f"<b>📊 统计功效提示</b>：{html.escape(str(sig.get('verdict', '样本不足')))}</div>"
        )
    doc = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>50 笔盲测评分报告</title>
<style>body{{font-family:"Microsoft YaHei",sans-serif;max-width:1040px;margin:24px auto;padding:0 16px;}}
table{{width:100%;border-collapse:collapse;font-size:13px;margin:12px 0;}}th,td{{padding:6px 8px;border-bottom:1px solid #e2e8f0;text-align:left;}}th{{background:#f1f5f9;}}</style>
</head><body>
<h1>50 笔主观盲测解封评分报告（Seed {res['seed']}）</h1>
<p><b>核心结论</b>：选中「买」({st['buy']['n']}笔) 均R <b>{st['buy']['avg_r']:+.2f}R</b> vs 系统全选({st['all']['n']}笔) <b>{st['all']['avg_r']:+.2f}R</b> → 主观超额 <b>{res['alpha_vs_all']:+.2f}R</b>；买 vs 不买差值 <b>{res['alpha_vs_skip']:+.2f}R</b>。</p>
{sig_html}
<h2>按理由标签归因</h2>
<table><thead><tr><th>理由标签</th><th>笔数</th><th>主要决策</th><th>实际均R</th><th>先摸+10%</th></tr></thead><tbody>{tag_html}</tbody></table>
<h2>逐笔揭晓明细</h2>
<table><thead><tr><th>#</th><th>形态</th><th>标的</th><th>信号日</th><th>决策</th><th>标签</th><th>实际R</th><th>60日结局</th></tr></thead><tbody>{rows_html}</tbody></table>
</body></html>"""
    out_html.write_text(doc, encoding="utf8")


def main() -> None:
    ap = argparse.ArgumentParser(description="50 笔主观盲测解封评分脚本")
    ap.add_argument("--decisions", required=True, help="由 blind50_trainer.html 导出的决策 CSV 路径")
    ap.add_argument("--sealed", default=str(MB.SEALED_ANS_OUT), help="加密答案封包路径")
    ap.add_argument("--passphrase", default=None, help="封包口令（缺省读本地 blind50/.seal_key）")
    ap.add_argument("--allow-partial", action="store_true", help="允许未满 50 题提前评分")
    args = ap.parse_args()

    res = grade_decisions(
        Path(args.decisions),
        sealed_path=Path(args.sealed),
        passphrase=args.passphrase,
        allow_partial=args.allow_partial,
    )
    st = res["stats"]
    print("=" * 78)
    print(f"[blind50 解封评分] Seed={res['seed']} | 已答={res['answered']}/{res['total']}")
    print(f"  系统全选: n={st['all']['n']:2d} | 均R={st['all']['avg_r']:+.2f}R | 中位={st['all']['med_r']:+.2f}R | 先摸+10%={st['all']['tp10_pct']:.1f}%")
    print(f"  人工选中: n={st['buy']['n']:2d} | 均R={st['buy']['avg_r']:+.2f}R | 中位={st['buy']['med_r']:+.2f}R | 主观超额={res['alpha_vs_all']:+.2f}R")
    sig = res.get("significance") or {}
    print(f"  人工放弃: n={st['skip']['n']:2d} | 均R={st['skip']['avg_r']:+.2f}R | 买-不买差值={res['alpha_vs_skip']:+.2f}R")
    if sig.get("testable"):
        print(
            f"  统计检验: 95%CI=[{sig['ci95_low']:+.2f}R, {sig['ci95_high']:+.2f}R] | "
            f"置换单侧p={sig['p_perm_one_sided']:.4f} 双侧p={sig['p_perm_two_sided']:.4f} | "
            f"80%功效MDE(单侧)={sig['mde_r_one_sided']:.2f}R (检出+0.5R功效={sig['power_at_050r_pct']:.1f}%)"
        )
    print(f"  功效判定: {sig.get('verdict', '')}")
    out_html = MB.OUT_IMG_DIR / f"blind50_grade_report_seed{res['seed']}.html"
    write_grade_html(res, out_html)
    print(f"评分网页报告已保存: {out_html}")
    print("=" * 78)


if __name__ == "__main__":
    main()
