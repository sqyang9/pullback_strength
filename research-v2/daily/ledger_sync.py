#!/usr/bin/env python3
"""口径一前瞻三本账每日同步接线器（对应 ledger_README.md 第 1-4 条）。

不修改任何冻结信号定义（signals.py / daily_scan.py / build_report.py）。
由 after_close.py 在每日扫描与报告生成后调用，亦可独立对任意 local_runs/<dir> 幂等运行：
  1. 原始信号账（quiz/raw_signal_ledger.csv）：T 日新确认信号 append-only 永久入账，带 signals.py SHA256；
  2. 逐日回放校验：比对昨日原始账名单 vs 今日重扫的昨日名单，不一致显式报警；
  3. T+1 可执行判定（quiz/executable_ledger.csv）：对待判信号取 cut 当日真实开盘/停牌/一字涨停
     （含除权坐标核对与数据报错区分），追加 可执行/放弃/未成交/等待/取消/待核验；
  4. 四组前瞻记录表（quiz/forward_record.csv）：仅对新判定的「可执行」信号追加待填行（买/不买/观察 + 理由标签），
     与原始账/可执行账交叉核对，绝不回改历史行；
  5. 向当日 report.md / report.html 幂等注入前瞻账本与回放状态节（LEDGER_AUDIT 标记）。

用法：
  python -X utf8 -B research-v2/daily/ledger_sync.py --run <run_dir> [--bars <qfq_parquet_dir>]
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO = BASE.parent
KDATA = REPO.parents[1] / "kdata"
QFQ_CACHE = BASE / "local_runs" / "qfq"
QUIZ_DIR = BASE / "quiz"
FORWARD_CSV = QUIZ_DIR / "forward_record.csv"
SUBJ_CSV = QUIZ_DIR / "subjective_trades.csv"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ledger as L  # noqa: E402
import signals as S  # noqa: E402
import event_risk as ER  # noqa: E402

MD_START = "<!-- LEDGER_AUDIT_START -->"
MD_END = "<!-- LEDGER_AUDIT_END -->"
HTML_START = "<!-- LEDGER_AUDIT_HTML_START -->"
HTML_END = "<!-- LEDGER_AUDIT_HTML_END -->"

FORWARD_FIELDS = [
    "signal_date", "code", "sym", "name", "pattern",
    "confirm_price", "invalid_price", "check_date", "open_price",
    "exec_status", "decision", "reason_tag", "notes", "recorded_at",
]
SUBJ_FIELDS = [
    "交易日期", "代码", "名称", "方向", "价格", "股数", "形态",
    "止损位", "理由标签", "剩余股数", "备注",
]
_CST = timezone(timedelta(hours=8))


def _limit_pct(sym: str, dt: pd.Timestamp) -> float:
    code = sym[2:] if sym[:2].lower() in ("sh", "sz", "bj") else sym
    if code.startswith(("688", "689")):
        return 0.20
    if code.startswith(("300", "301")):
        return 0.20 if dt >= pd.Timestamp("2020-08-24") else 0.10
    if sym.lower().startswith("bj") or code.startswith(("8", "4", "920")):
        return 0.30
    return 0.10


def is_one_word_limit_up(sym: str, dt: pd.Timestamp, o: float, h: float, l: float, prev_close: float) -> bool:
    if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(prev_close)):
        return False
    if o <= 0 or prev_close <= 0:
        return False
    if not (abs(o - h) <= 1e-6 * o and abs(o - l) <= 1e-6 * o):
        return False
    chg = o / prev_close - 1.0
    lim = _limit_pct(sym, dt)
    if chg >= lim - 0.008:
        return True
    # ST 5% one-word limit-up approximation on 10% main board
    return lim == 0.10 and (0.044 <= chg <= 0.056)


def _load_raw_bar_df(sym: str, cut: str, kdata_dir: Path = KDATA) -> pd.DataFrame | None:
    p = kdata_dir / "parquet" / "day" / "none" / sym[:2].upper() / f"{sym[2:]}.parquet"
    if not p.is_file():
        return None
    cols = ["datetime", "open", "high", "low", "close", "volume"]
    raw = pd.read_parquet(p, columns=cols).rename(columns={"datetime": "date"})
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    raw = raw.loc[raw["date"] <= pd.Timestamp(cut)].sort_values("date").drop_duplicates("date", keep="last")
    raw = raw.loc[raw["volume"] > 0].reset_index(drop=True)
    return raw if len(raw) else None


def _load_qfq_bar_df(sym: str, cut: str, bars_dir: Path | None = None,
                     kdata_dir: Path = KDATA, qfq_cache: Path = QFQ_CACHE) -> pd.DataFrame | None:
    if bars_dir is not None:
        bp = bars_dir / f"{sym}.parquet"
        if bp.is_file():
            df = pd.read_parquet(bp)
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            df = df.loc[df["date"] <= pd.Timestamp(cut)].sort_values("date").reset_index(drop=True)
            return df if len(df) else None
    raw = _load_raw_bar_df(sym, cut, kdata_dir=kdata_dir)
    if raw is None:
        return None
    fac_p = qfq_cache / f"{sym}.json"
    if not fac_p.is_file():
        return raw
    fac = json.loads(fac_p.read_text(encoding="utf8"))["rows"]
    raw_in = raw.rename(columns={"date": "day"})
    df = S.qfq_df(raw_in, fac, min_bars=1)
    if df is None or not len(df):
        return raw
    scale = float(raw["close"].iloc[-1]) / float(df["close"].iloc[-1])
    if not np.isclose(scale, 1.0, rtol=1e-12):
        df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]] * scale
    return df.reset_index(drop=True)


def evaluate_pending_t1(pending_rows: list[dict[str, Any]], cut: str,
                        coverage: dict[str, str] | None = None,
                        bars_dir: Path | None = None,
                        kdata_dir: Path = KDATA,
                        qfq_cache: Path = QFQ_CACHE) -> list[dict[str, Any]]:
    """Build T+1 executable adjudication input rows for all pending signals with signal_date < cut."""
    cut_ts = pd.Timestamp(cut).normalize()
    cov = coverage or {}
    out = []
    for p in pending_rows:
        sig_date = str(p["signal_date"])[:10]
        if sig_date >= cut:
            continue
        sym = str(p["sym"])
        inv_raw = float(p["invalid_price"])
        cov_st = str(cov.get(sym, ""))

        # Distinguish upstream data error from genuine suspension
        if cov_st.startswith("error"):
            out.append(dict(
                signal_date=sig_date, code=p["code"], sym=sym, name=p["name"], pattern=p["pattern"],
                check_date=cut, status="待核验", open_price=None, invalid_price=inv_raw,
                reason=f"行情/复权读取异常({cov_st[:80]})，不判停牌或可执行",
            ))
            continue

        df_qfq = _load_qfq_bar_df(sym, cut, bars_dir=bars_dir, kdata_dir=kdata_dir, qfq_cache=qfq_cache)
        df_raw = _load_raw_bar_df(sym, cut, kdata_dir=kdata_dir)
        if df_qfq is None and df_raw is None:
            out.append(dict(
                signal_date=sig_date, code=p["code"], sym=sym, name=p["name"], pattern=p["pattern"],
                check_date=cut, status="待核验", open_price=None, invalid_price=inv_raw,
                reason="本地未找到该股日线数据",
            ))
            continue

        df_use = df_qfq if df_qfq is not None else df_raw
        hit = df_use.loc[df_use["date"] == cut_ts]
        if hit.empty:
            # No bar on cut while data pipeline succeeded -> genuinely suspended on cut
            out.append(dict(
                signal_date=sig_date, code=p["code"], sym=sym, name=p["name"], pattern=p["pattern"],
                check_date=cut, open_price=None, invalid_price=inv_raw,
                suspended=True, wait_days=int(p.get("wait_days", 0)) + 1,
            ))
            continue

        idx = int(hit.index[0])
        o = float(df_use["open"].iloc[idx])
        h = float(df_use["high"].iloc[idx])
        l = float(df_use["low"].iloc[idx])
        prev_close = float(df_use["close"].iloc[idx - 1]) if idx > 0 else np.nan
        lu = is_one_word_limit_up(sym, cut_ts, o, h, l, prev_close)

        # Coordinate consistency check if corporate action occurred between signal_date and cut
        inv_adj = inv_raw
        extra_note = ""
        if df_qfq is not None and df_raw is not None:
            sig_ts = pd.Timestamp(sig_date).normalize()
            rq = df_qfq.loc[df_qfq["date"] == sig_ts]
            rr = df_raw.loc[df_raw["date"] == sig_ts]
            if not rq.empty and not rr.empty:
                cq, cr = float(rq["close"].iloc[0]), float(rr["close"].iloc[0])
                if cq > 0 and cr > 0 and abs(cq / cr - 1.0) > 1e-4:
                    ratio = cq / cr
                    inv_adj = inv_raw * ratio
                    extra_note = f"（期间除权调整因子{ratio:.6f}，失效位{inv_raw:.4f}→{inv_adj:.4f}）"

        row = dict(
            signal_date=sig_date, code=p["code"], sym=sym, name=p["name"], pattern=p["pattern"],
            check_date=cut, open_price=o, invalid_price=inv_adj,
            suspended=False, limit_up_one_word=lu, wait_days=int(p.get("wait_days", 0)),
        )
        if extra_note:
            st, auto_r = L.classify_executable(o, inv_adj, suspended=False, limit_up_one_word=lu)
            row["status"] = st
            row["reason"] = auto_r + extra_note
        out.append(row)
    return out


def ensure_optional_ledgers(forward_path: Path = FORWARD_CSV, subj_path: Path = SUBJ_CSV) -> None:
    """Create header-only forward_record.csv and subjective_trades.csv if absent; never overwrite."""
    for path, fields in [(forward_path, FORWARD_FIELDS), (subj_path, SUBJ_FIELDS)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.stat().st_size == 0:
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerow(fields)


def sync_forward_record(raw_path: Path, exec_path: Path, forward_path: Path = FORWARD_CSV) -> dict[str, int]:
    """Append newly adjudicated「可执行」signals into forward_record.csv (idempotent, never mutates filled rows)."""
    ensure_optional_ledgers(forward_path=forward_path)
    raw_rows = {L._key(r): r for r in L._read_rows(str(raw_path), L.RAW_FIELDS)}
    exec_rows = [r for r in L._read_rows(str(exec_path), L.EXEC_FIELDS) if r["status"] == "可执行"]

    with forward_path.open("r", encoding="utf-8-sig", newline="") as f:
        existing_rows = list(csv.DictReader(f))
    existing_keys = {(r["signal_date"], r["code"], r["pattern"]) for r in existing_rows}

    added = 0
    now_s = datetime.now(_CST).isoformat(timespec="seconds")
    to_add = []
    for er in exec_rows:
        k = L._key(er)
        if k in existing_keys:
            continue
        rr = raw_rows.get(k, {})
        to_add.append(dict(
            signal_date=er["signal_date"], code=er["code"], sym=er["sym"],
            name=er["name"], pattern=er["pattern"],
            confirm_price=rr.get("confirm_price", ""),
            invalid_price=er["invalid_price"],
            check_date=er["check_date"],
            open_price=er["open_price"],
            exec_status=er["status"],
            decision="待填",
            reason_tag="",
            notes="",
            recorded_at=now_s,
        ))
        existing_keys.add(k)
        added += 1

    if to_add:
        with forward_path.open("a", encoding="utf-8-sig", newline="") as f:
            csv.DictWriter(f, fieldnames=FORWARD_FIELDS).writerows(to_add)
    return dict(added=added, total=len(existing_rows) + added)


def _replace_marker(text: str, start: str, end: str, block: str, before_tag: str | None = None) -> str:
    pat = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    wrapped = f"{start}\n{block}\n{end}"
    if pat.search(text):
        return pat.sub(lambda _: wrapped, text, count=1)
    if before_tag and before_tag in text:
        return text.replace(before_tag, wrapped + "\n" + before_tag, 1)
    return text.rstrip() + "\n\n" + wrapped + "\n"


def inject_report_audit(run_dir: Path, summary: dict[str, Any]) -> None:
    rep = summary["replay"]
    rep_badge = "一致" if rep["consistent"] else f"报警（差异 {len(rep['differences'])} 项）"
    rep_color = "#166534" if rep["consistent"] else "#b91c1c"
    rep_bg = "#dcfce7" if rep["consistent"] else "#fee2e2"

    ev_items = summary.get("event_risks") or []
    ev_warn = [x for x in ev_items if x["flags"]]
    md_lines = [
        "---",
        "",
        "## 前瞻三本账同步、回放校验与事件/ST风险提示（只读核查，定义冻结未改）",
        "",
        f"- 截止日：`{summary['cut']}` | `signals.py` 指纹：`{summary['definition_hash'][:16]}...`",
        f"- **原始信号账（`quiz/raw_signal_ledger.csv`）**：当日新入账 **{summary['raw_added']}** 笔（幂等跳过 {summary['raw_skipped']}，累计 {summary['raw_total']} 笔）",
        f"- **可执行账（`quiz/executable_ledger.csv`）**：当日新判 T+1 **{summary['exec_added']}** 笔（待核验 {summary['exec_verify']}，仍待 T+1/复牌 {summary['pending_after']} 笔）",
        f"- **前瞻四组表（`quiz/forward_record.csv`）**：新增待填决策行 **{summary['forward_added']}** 笔（累计 {summary['forward_total']} 笔）",
        f"- **逐日回放校验（比对 `{summary['prev_cut'] or '无前日'}`）**：**{rep_badge}**（共同 {rep['common']} 笔，昨日有今日无 {len(rep['only_in_yesterday'])}，今日多出 {len(rep['only_in_today'])}，字段差异 {len(rep['field_differences'])}）",
        f"- **事件 / ST 风险扫描**：共检查候选 **{len(ev_items)}** 只，触发风险/注意提示 **{len(ev_warn)}** 只（只作提示，不改冻结名单）",
    ]
    if ev_warn:
        md_lines += ["", "| 代码 | 名称 | 形态 | 风险等级 | 风险提示（解禁/减持/业绩雷/ST/低流动性） |", "|---|---|---|---|---|"]
        for x in ev_warn:
            md_lines.append(f"| `{x['sym']}` | {x['name']} | {x.get('form','')} | **{x['risk_level']}** | {'；'.join(x['flags'])} |")
    md_block = "\n".join(md_lines)

    ev_html = ""
    if ev_warn:
        erows = "".join(
            f"<tr><td style='padding:4px 8px;border-bottom:1px solid #e2e8f0;'><code>{html.escape(x['sym'])}</code> {html.escape(x['name'])}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #e2e8f0;'>{html.escape(str(x.get('form','')))}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #e2e8f0;font-weight:700;color:{'#b91c1c' if x['risk_level']=='高风险' else '#b45309'};'>{html.escape(x['risk_level'])}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #e2e8f0;'>{html.escape('；'.join(x['flags']))}</td></tr>"
            for x in ev_warn
        )
        ev_html = (
            "<table style='width:100%;border-collapse:collapse;margin-top:8px;font-size:12px;'>"
            "<thead><tr style='background:#f1f5f9;'><th style='text-align:left;padding:4px 8px;'>标的</th>"
            "<th style='text-align:left;padding:4px 8px;'>形态</th><th style='text-align:left;padding:4px 8px;'>等级</th>"
            "<th style='text-align:left;padding:4px 8px;'>风险提示（只读，不改定义）</th></tr></thead>"
            f"<tbody>{erows}</tbody></table>"
        )

    html_block = f"""<div style="margin:18px 0;padding:14px 18px;border:1px solid #cbd5e1;border-radius:10px;background:#f8fafc;font-family:'Microsoft YaHei',sans-serif;font-size:13px;line-height:1.6;">
  <div style="font-weight:700;font-size:15px;margin-bottom:8px;color:#0f172a;">
    前瞻三本账同步、回放校验与事件/ST风险提示（冻结定义未改）
    <span style="display:inline-block;margin-left:8px;padding:2px 8px;border-radius:999px;font-size:12px;background:{rep_bg};color:{rep_color};">回放：{html.escape(rep_badge)}</span>
  </div>
  <div>截止日 <code>{html.escape(summary['cut'])}</code> · <code>signals.py</code> 哈希 <code>{html.escape(summary['definition_hash'][:16])}</code></div>
  <div>• 原始信号账（<code>quiz/raw_signal_ledger.csv</code>）：今日新增 <b>{summary['raw_added']}</b> 笔（幂等跳过 {summary['raw_skipped']}，累计 {summary['raw_total']} 笔）</div>
  <div>• 可执行账（<code>quiz/executable_ledger.csv</code>）：今日 T+1 新判 <b>{summary['exec_added']}</b> 笔（待核验 {summary['exec_verify']}，仍待判 {summary['pending_after']} 笔）</div>
  <div>• 四组前瞻表（<code>quiz/forward_record.csv</code>）：新增待填行 <b>{summary['forward_added']}</b> 笔（累计 {summary['forward_total']} 笔）</div>
  <div>• 昨日回放（<code>{html.escape(str(summary['prev_cut'] or '无前日'))}</code>）：共同 {rep['common']} / 昨日有今日无 {len(rep['only_in_yesterday'])} / 今日多出 {len(rep['only_in_today'])} / 字段差异 {len(rep['field_differences'])}</div>
  <div>• 事件/ST风险核查：检查近期候选 <b>{len(ev_items)}</b> 只，触发提示 <b>{len(ev_warn)}</b> 只（限售解禁/减持/业绩雷/ST/低流动性）</div>
  {ev_html}
</div>"""

    md_p = run_dir / "report.md"
    if md_p.is_file():
        md_p.write_text(_replace_marker(md_p.read_text(encoding="utf8"), MD_START, MD_END, md_block), encoding="utf8")
    html_p = run_dir / "report.html"
    if html_p.is_file():
        html_p.write_text(_replace_marker(html_p.read_text(encoding="utf8"), HTML_START, HTML_END, html_block, before_tag="</body>"), encoding="utf8")


def sync_run(run_dir: Path, bars_dir: Path | None = None,
             raw_path: Path = Path(L.RAW_LEDGER),
             exec_path: Path = Path(L.EXEC_LEDGER),
             forward_path: Path = FORWARD_CSV,
             subj_path: Path = SUBJ_CSV,
             kdata_dir: Path = KDATA,
             qfq_cache: Path = QFQ_CACHE,
             inject_report: bool = True,
             check_online: bool = True) -> dict[str, Any]:
    scan_res = json.loads((run_dir / "scan_result.json").read_text(encoding="utf8"))
    cut = str(scan_res["cut"])[:10]
    cov_p = run_dir / "coverage.json"
    coverage = json.loads(cov_p.read_text(encoding="utf8")) if cov_p.is_file() else {}

    L.ensure_ledgers(str(raw_path), str(exec_path))
    ensure_optional_ledgers(forward_path=forward_path, subj_path=subj_path)
    dhash = L.definition_hash()

    # 1. Append today's T-day newly confirmed frozen signals into raw ledger
    new_sigs = L.extract_new_signals(scan_res, cut=cut)
    raw_res = L.append_raw(new_sigs, definition_hash_value=dhash, path=str(raw_path))

    # 2. Replay check against previous trading day (from market.csv)
    prev_cut = None
    mkt_p = run_dir / "market.csv"
    if mkt_p.is_file():
        mkt_dates = sorted(pd.read_csv(mkt_p, usecols=["date"])["date"].astype(str).str[:10].unique())
        earlier = [d for d in mkt_dates if d < cut]
        if earlier:
            prev_cut = earlier[-1]

    all_raw_rows = L._read_rows(str(raw_path), L.RAW_FIELDS)
    if prev_cut:
        yest_raw = [r for r in all_raw_rows if r["signal_date"] == prev_cut]
        today_rescan = L.extract_new_signals(scan_res, cut=prev_cut)
        replay = L.replay_check(yest_raw, today_rescan)
    else:
        replay = L.replay_check([], [])

    # 3. T+1 executable adjudication for all pending raw signals with signal_date < cut
    pending_before = L.pending_executable(str(raw_path), str(exec_path))
    t1_inputs = evaluate_pending_t1(
        pending_before, cut=cut, coverage=coverage,
        bars_dir=bars_dir, kdata_dir=kdata_dir, qfq_cache=qfq_cache,
    )
    exec_res = L.append_executable(t1_inputs, definition_hash_value=dhash, path=str(exec_path))
    pending_after = L.pending_executable(str(raw_path), str(exec_path))

    # 4. Sync newly executable signals to forward_record.csv (4-group tracking)
    fwd_res = sync_forward_record(raw_path, exec_path, forward_path=forward_path)

    # 5. Read-only Event / ST / Unlock / Notice risk check on recent confirmed candidates (never alters signals!)
    cand_for_ev = []
    for key, flab in [("platform_sig", "平台"), ("vcp_sig", "VCP"), ("trough_sig", "trough")]:
        for r in scan_res.get(key) or []:
            cand_for_ev.append(dict(sym=r["sym"], name=r.get("name", ""), form=flab))
    event_risks = ER.batch_check_candidates(cand_for_ev, cut=cut, online=check_online)

    summary = dict(
        cut=cut,
        prev_cut=prev_cut,
        definition_hash=dhash,
        raw_added=len(raw_res["added"]),
        raw_skipped=len(raw_res["skipped_duplicates"]),
        raw_total=len(all_raw_rows),
        exec_added=len(exec_res["added"]),
        exec_skipped_dup=len(exec_res["skipped_duplicates"]),
        exec_skipped_term=len(exec_res["skipped_terminal"]),
        exec_verify=len(exec_res["pending_verification"]),
        pending_after=len(pending_after),
        forward_added=fwd_res["added"],
        forward_total=fwd_res["total"],
        replay=replay,
        event_risks=event_risks,
    )
    (run_dir / "ledger_sync.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    if inject_report:
        inject_report_audit(run_dir, summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description="口径一前瞻三本账每日同步与回放校验")
    ap.add_argument("--run", required=True, help="research-v2/local_runs/<dir>")
    ap.add_argument("--bars", default=None, help="临时复权 parquet 目录（可选，默认读 kdata+qfq 缓存）")
    ap.add_argument("--no-report", action="store_true", help="不向 report.md/html 注入状态节")
    args = ap.parse_args()

    s = sync_run(Path(args.run), bars_dir=Path(args.bars) if args.bars else None, inject_report=not args.no_report)
    rep = s["replay"]
    print(
        f"ledger_sync cut={s['cut']} | raw +{s['raw_added']} (dup {s['raw_skipped']}, tot {s['raw_total']}) | "
        f"exec +{s['exec_added']} (verify {s['exec_verify']}, pending {s['pending_after']}) | "
        f"fwd +{s['forward_added']} (tot {s['forward_total']}) | "
        f"replay({s['prev_cut']}) consistent={rep['consistent']} diffs={len(rep['differences'])}",
        flush=True,
    )
    if not rep["consistent"]:
        print("[WARN] 逐日回放发现不一致，详见 ledger_sync.json:", rep["differences"], flush=True)


if __name__ == "__main__":
    main()
