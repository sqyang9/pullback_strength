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
import sys
from pathlib import Path
from typing import Any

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
    s_buy = _stats([r for r in merged if r["decision"] == "买"])
    s_skip = _stats([r for r in merged if r["decision"] == "不买"])
    s_watch = _stats([r for r in merged if r["decision"] == "观察"])
    alpha_vs_all = (s_buy["avg_r"] - s_all["avg_r"]) if s_buy["n"] else 0.0
    alpha_vs_skip = (s_buy["avg_r"] - s_skip["avg_r"]) if (s_buy["n"] and s_skip["n"]) else 0.0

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
    doc = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>50 笔盲测评分报告</title>
<style>body{{font-family:"Microsoft YaHei",sans-serif;max-width:1040px;margin:24px auto;padding:0 16px;}}
table{{width:100%;border-collapse:collapse;font-size:13px;margin:12px 0;}}th,td{{padding:6px 8px;border-bottom:1px solid #e2e8f0;text-align:left;}}th{{background:#f1f5f9;}}</style>
</head><body>
<h1>50 笔主观盲测解封评分报告（Seed {res['seed']}）</h1>
<p><b>核心结论</b>：选中「买」({st['buy']['n']}笔) 均R <b>{st['buy']['avg_r']:+.2f}R</b> vs 系统全选({st['all']['n']}笔) <b>{st['all']['avg_r']:+.2f}R</b> → 主观超额 <b>{res['alpha_vs_all']:+.2f}R</b>；买 vs 不买差值 <b>{res['alpha_vs_skip']:+.2f}R</b>。</p>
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
    print(f"  人工放弃: n={st['skip']['n']:2d} | 均R={st['skip']['avg_r']:+.2f}R | 买-不买差值={res['alpha_vs_skip']:+.2f}R")
    out_html = MB.OUT_IMG_DIR / f"blind50_grade_report_seed{res['seed']}.html"
    write_grade_html(res, out_html)
    print(f"评分网页报告已保存: {out_html}")
    print("=" * 78)


if __name__ == "__main__":
    main()
