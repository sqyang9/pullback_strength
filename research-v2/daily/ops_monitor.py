#!/usr/bin/env python3
"""运维健康检查：复权因子历史漂移快照监控 + 双口径当日报告缺失告警。

只读检查，不修改任何冻结信号口径：
  1. 复权因子快照与漂移检测（research-v2/local_runs/_qfq_snapshots/）：
     - 对每只股票的缓存新浪前复权因子序列按日期排序，提取相邻除权日比值 f[i]/f[i+1]（对新增除权不变量！）
     - 与上一份快照逐股比对历史日期段的相邻比值：
       * 新增最新除权日 -> 正常新除权（new_exdiv），不误报；
       * 既有历史日期的比值变化 > 1e-5 -> 历史复权因子被上游改写（historical_drifts），显式报警！
  2. 双口径当日报告完整度体检：
     - 口径一：最新 local_runs/<cut>_*/report.html 存在且含行情图、PSF_V2 节、LEDGER_AUDIT 节，
       且 ledger_sync.json 回放 consistent=True；
     - 口径二：systematic_k2/reports/k2_order_<cut>.html 存在，且 k2_daily_signals.csv 含 <cut>；
  3. 告警落盘：
     - 写入 logs/ops_health_<cut>.json 与追加 logs/ops_health.log；
     - 若存在缺报/漂移/回放不一致，写入 logs/ALERT_MISSING_REPORT_<cut>.txt 并打印醒目 [ALERT]；
     - 若当日全部通过，自动清理同日旧告警文件。

用法：
  python -X utf8 -B research-v2/daily/ops_monitor.py [--cut YYYY-MM-DD] [--strict]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO = BASE.parent
KDATA = REPO.parents[1] / "kdata"
RUNS_DIR = BASE / "local_runs"
QFQ_DIR = RUNS_DIR / "qfq"
SNAP_DIR = RUNS_DIR / "_qfq_snapshots"
K2_DIR = REPO / "systematic_k2"
LOGS_DIR = REPO / "logs"

_CST = timezone(timedelta(hours=8))
DRIFT_TOL = 1e-5
MAX_SNAPSHOTS = 30


def detect_target_cut(kdata_dir: Path = KDATA) -> str:
    cal_p = kdata_dir / "_calendar.json"
    if cal_p.is_file():
        cal = json.loads(cal_p.read_text(encoding="utf8"))
        intraday = os.environ.get("PULLBACK_INTRADAY") == "1" or datetime.now(_CST).hour < 15
        if intraday:
            today = date.today().isoformat()
            prev = [d for d in cal.get("dates", []) if d < today]
            if prev:
                return max(prev)
        if cal.get("last"):
            return str(cal["last"])[:10]
    return date.today().isoformat()


def _normalize_qfq_ratios(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build ex-div-invariant adjacent ratio map: date_i -> round(f[i]/f[i+1], 8).

    When a brand new corporate action occurs on date T_new > T_prev_max, all historical f[i]
    are rescaled by the same constant, so every historical adjacent ratio f[i]/f[i+1] stays
    strictly invariant! Only an upstream historical rewrite changes historical adjacent ratios.
    """
    pts = []
    for r in rows:
        d = str(r.get("d", ""))[:10]
        try:
            fv = float(r["f"])
        except (KeyError, TypeError, ValueError):
            continue
        if d and fv > 0:
            pts.append((d, fv))
    pts.sort(key=lambda x: x[0])
    # Deduplicate same date keeping last
    dedup: list[tuple[str, float]] = []
    for d, fv in pts:
        if dedup and dedup[-1][0] == d:
            dedup[-1] = (d, fv)
        else:
            dedup.append((d, fv))
    if not dedup:
        return dict(n=0, latest_d="", ratios={}, sig="")
    ratios: dict[str, float] = {}
    for i in range(len(dedup) - 1):
        d_i, f_i = dedup[i]
        _, f_next = dedup[i + 1]
        ratios[d_i] = round(f_i / f_next, 8)
    raw_sig = json.dumps(ratios, sort_keys=True, separators=(",", ":")).encode("utf8")
    return dict(
        n=len(dedup),
        latest_d=dedup[-1][0],
        ratios=ratios,
        sig=hashlib.sha256(raw_sig).hexdigest()[:16],
    )


def build_qfq_snapshot(qfq_dir: Path = QFQ_DIR) -> dict[str, dict[str, Any]]:
    snap: dict[str, dict[str, Any]] = {}
    if not qfq_dir.exists():
        return snap
    for fp in sorted(qfq_dir.glob("*.json")):
        sym = fp.stem
        try:
            obj = json.loads(fp.read_text(encoding="utf8"))
            rows = obj.get("rows") or []
            snap[sym] = _normalize_qfq_ratios(rows)
        except Exception:
            snap[sym] = dict(n=-1, latest_d="", ratios={}, sig="PARSE_ERROR")
    return snap


def compare_qfq_snapshots(prev_snap: dict[str, dict[str, Any]],
                          cur_snap: dict[str, dict[str, Any]],
                          tol: float = DRIFT_TOL) -> dict[str, Any]:
    new_exdiv = []
    historical_drifts = []
    parse_errors = []
    missing_syms = sorted(set(prev_snap) - set(cur_snap))
    added_syms = sorted(set(cur_snap) - set(prev_snap))

    for sym, cur in cur_snap.items():
        if cur.get("sig") == "PARSE_ERROR":
            parse_errors.append(sym)
            continue
        prev = prev_snap.get(sym)
        if prev is None or prev.get("sig") == "PARSE_ERROR":
            continue
        if cur.get("sig") == prev.get("sig") and cur.get("latest_d") == prev.get("latest_d"):
            continue
        # Compare all historical ratio dates present in BOTH prev and cur
        p_rat = prev.get("ratios") or {}
        c_rat = cur.get("ratios") or {}
        changed_dates = []
        for d, pv in p_rat.items():
            if d not in c_rat:
                changed_dates.append(dict(date=d, prev=pv, cur=None))
            elif abs(float(c_rat[d]) - float(pv)) > tol:
                changed_dates.append(dict(date=d, prev=pv, cur=c_rat[d]))
        if changed_dates:
            historical_drifts.append(dict(
                sym=sym, n_changed=len(changed_dates),
                samples=changed_dates[:3],
                prev_latest=prev.get("latest_d"), cur_latest=cur.get("latest_d"),
            ))
        elif cur.get("latest_d", "") > prev.get("latest_d", ""):
            new_exdiv.append(dict(sym=sym, prev_latest=prev.get("latest_d"), cur_latest=cur.get("latest_d")))

    return dict(
        total_symbols=len(cur_snap),
        prev_symbols=len(prev_snap),
        added_symbols=len(added_syms),
        missing_symbols=len(missing_syms),
        parse_errors=parse_errors,
        new_exdiv_count=len(new_exdiv),
        new_exdiv_samples=new_exdiv[:10],
        historical_drift_count=len(historical_drifts),
        historical_drifts=historical_drifts[:30],
    )


def run_qfq_drift_monitor(cut: str, qfq_dir: Path = QFQ_DIR, snap_dir: Path = SNAP_DIR) -> dict[str, Any]:
    snap_dir.mkdir(parents=True, exist_ok=True)
    cur_snap = build_qfq_snapshot(qfq_dir)
    # Find latest previous snapshot strictly before cut
    prev_files = sorted(
        [p for p in snap_dir.glob("snapshot_*.json") if p.stem[9:19] < cut],
        key=lambda p: p.name,
    )
    if prev_files:
        prev_path = prev_files[-1]
        prev_obj = json.loads(prev_path.read_text(encoding="utf8"))
        prev_snap = prev_obj.get("symbols") or {}
        diff = compare_qfq_snapshots(prev_snap, cur_snap)
        diff["prev_snapshot"] = prev_path.name
    else:
        diff = dict(
            total_symbols=len(cur_snap), prev_symbols=0, added_symbols=len(cur_snap),
            missing_symbols=0, parse_errors=[s for s, v in cur_snap.items() if v.get("sig") == "PARSE_ERROR"],
            new_exdiv_count=0, new_exdiv_samples=[], historical_drift_count=0,
            historical_drifts=[], prev_snapshot=None,
        )

    out_snap = snap_dir / f"snapshot_{cut}.json"
    out_snap.write_text(
        json.dumps(dict(cut=cut, created_at=datetime.now(_CST).isoformat(timespec="seconds"), symbols=cur_snap),
                   ensure_ascii=False, separators=(",", ":")),
        encoding="utf8",
    )
    # Retain only last MAX_SNAPSHOTS files
    all_snaps = sorted(snap_dir.glob("snapshot_*.json"), key=lambda p: p.name)
    for old in all_snaps[:-MAX_SNAPSHOTS]:
        try:
            old.unlink()
        except OSError:
            pass
    return diff


def check_reports_health(cut: str, runs_dir: Path = RUNS_DIR, k2_dir: Path = K2_DIR) -> dict[str, Any]:
    alerts: list[str] = []

    # 1. Caliber 1 report check
    c1_dirs = sorted(
        [p for p in runs_dir.iterdir() if p.is_dir() and p.name.startswith(cut + "_")]
        if runs_dir.exists() else [],
        key=lambda p: p.name,
    )
    c1_info: dict[str, Any] = dict(ok=False, run_dir=None, checks={})
    if not c1_dirs:
        alerts.append(f"口径一缺失 {cut} 运行目录（local_runs/{cut}_* 不存在）")
    else:
        rdir = c1_dirs[-1]
        c1_info["run_dir"] = str(rdir)
        rep_p = rdir / "report.html"
        ls_p = rdir / "ledger_sync.json"
        checks = {}
        if rep_p.is_file() and rep_p.stat().st_size > 1000:
            txt = rep_p.read_text(encoding="utf8", errors="ignore")
            checks["report_html"] = True
            checks["has_chart"] = ("data:image/png" in txt)
            checks["has_psf_section"] = ("PSF_V2_HTML_START" in txt)
            checks["has_ledger_section"] = ("LEDGER_AUDIT_HTML_START" in txt)
        else:
            checks["report_html"] = False
        if ls_p.is_file():
            ls = json.loads(ls_p.read_text(encoding="utf8"))
            checks["ledger_sync_json"] = True
            checks["replay_consistent"] = bool((ls.get("replay") or {}).get("consistent", False))
            c1_gap_days = int(ls.get("gap_days", 0) or 0)
            c1_gap_alert = str(ls.get("gap_alert", "") or "").strip()
            da = ls.get("decision_audit") or {}
            checks["c1_no_gap"] = (c1_gap_days == 0 and not c1_gap_alert)
            checks["c1_decision_integrity"] = bool(da.get("integrity_ok", True))
            if not checks["c1_no_gap"]:
                alerts.append(f"口径一前瞻账漏跑缺口({cut}): {c1_gap_alert or f'gap_days={c1_gap_days}'}")
            if not checks["c1_decision_integrity"]:
                errs = (da.get("chain_errors") or []) + (da.get("untimestamped") or []) + (da.get("tampered") or [])
                alerts.append(f"口径一前瞻决策账完整性异常({cut}): {'；'.join(errs[:3])}")
        else:
            checks["ledger_sync_json"] = False
            checks["replay_consistent"] = False
        c1_info["checks"] = checks
        c1_info["ok"] = all(checks.values())
        if not checks.get("report_html"):
            alerts.append(f"口径一缺失 report.html: {rdir}")
        elif not checks.get("has_chart"):
            alerts.append(f"口径一 report.html 缺少图表: {rdir}")
        if not checks.get("ledger_sync_json"):
            alerts.append(f"口径一缺少 ledger_sync.json（前瞻三本账未同步）: {rdir}")
        elif not checks.get("replay_consistent"):
            alerts.append(f"口径一逐日回放校验发现不一致！详见 {ls_p}")

    # 2. Caliber 2 report & ledger check (incl. paper_nav gap alert linkage)
    k2_html = k2_dir / "reports" / f"k2_order_{cut}.html"
    k2_json = k2_dir / "reports" / f"k2_order_{cut}.json"
    k2_sig = k2_dir / "ledger" / "k2_daily_signals.csv"
    k2_nav = k2_dir / "ledger" / "k2_paper_nav.csv"
    k2_checks = dict(
        order_html=k2_html.is_file() and k2_html.stat().st_size > 500,
        signal_logged=False,
        no_nav_gap=True,
    )
    if k2_sig.is_file():
        with k2_sig.open("r", encoding="utf-8-sig", newline="") as f:
            k2_checks["signal_logged"] = any(r.get("signal_date") == cut for r in csv.DictReader(f))
    if k2_nav.is_file():
        with k2_nav.open("r", encoding="utf-8-sig", newline="") as f:
            nav_rows = list(csv.DictReader(f))
            today_nav = [r for r in nav_rows if r.get("date") == cut]
            if today_nav:
                ga = str(today_nav[-1].get("gap_alert", "")).strip()
                gd = int(float(today_nav[-1].get("gap_days", 0) or 0))
                if gd > 0 or ga:
                    k2_checks["no_nav_gap"] = False
                    alerts.append(f"口径二纸面净值存在漏跑缺口({cut}): {ga or f'gap_days={gd}'}")
    if k2_json.is_file():
        try:
            k2_obj = json.loads(k2_json.read_text(encoding="utf8"))
            for sw in (k2_obj.get("sector_warnings") or []):
                alerts.append(f"口径二持仓台账告警: {sw}")
        except Exception:
            pass
    k2_ok = all(k2_checks.values())
    if not k2_checks["order_html"]:
        alerts.append(f"口径二缺失当日执行单: {k2_html}")
    if not k2_checks["signal_logged"]:
        alerts.append(f"口径二信号账本未记录 {cut}: {k2_sig}")

    return dict(
        caliber1=c1_info,
        caliber2=dict(ok=k2_ok, order_html=str(k2_html), checks=k2_checks),
        alerts=alerts,
    )


def run_monitor(cut: str, runs_dir: Path = RUNS_DIR, qfq_dir: Path = QFQ_DIR,
                snap_dir: Path = SNAP_DIR, k2_dir: Path = K2_DIR,
                logs_dir: Path = LOGS_DIR) -> dict[str, Any]:
    logs_dir.mkdir(parents=True, exist_ok=True)
    qfq_res = run_qfq_drift_monitor(cut, qfq_dir=qfq_dir, snap_dir=snap_dir)
    rep_res = check_reports_health(cut, runs_dir=runs_dir, k2_dir=k2_dir)

    alerts = list(rep_res["alerts"])
    if qfq_res["historical_drift_count"] > 0:
        syms = [d["sym"] for d in qfq_res["historical_drifts"][:5]]
        alerts.append(
            f"复权因子历史漂移告警：{qfq_res['historical_drift_count']} 只股票历史复权比值被改写（示例: {', '.join(syms)}）"
        )
    if qfq_res["parse_errors"]:
        alerts.append(f"复权缓存解析失败 {len(qfq_res['parse_errors'])} 只")

    healthy = len(alerts) == 0
    report = dict(
        cut=cut,
        checked_at=datetime.now(_CST).isoformat(timespec="seconds"),
        healthy=healthy,
        alerts=alerts,
        qfq_drift=qfq_res,
        reports=rep_res,
    )
    (logs_dir / f"ops_health_{cut}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")

    alert_file = logs_dir / f"ALERT_MISSING_REPORT_{cut}.txt"
    if healthy:
        if alert_file.is_file():
            alert_file.unlink()
    else:
        body = [
            f"[ALERT] 盘后流水线异常 / 缺失提醒 — 截止日 {cut}",
            f"检查时间: {report['checked_at']}",
            "",
            "触发告警项：",
            *[f"  - {a}" for a in alerts],
            "",
            f"详见: {logs_dir / f'ops_health_{cut}.json'}",
        ]
        alert_file.write_text("\n".join(body) + "\n", encoding="utf8")

    hb = (
        f"{report['checked_at']} cut={cut} healthy={healthy} "
        f"c1_ok={rep_res['caliber1']['ok']} k2_ok={rep_res['caliber2']['ok']} "
        f"qfq_syms={qfq_res['total_symbols']} new_exdiv={qfq_res['new_exdiv_count']} "
        f"qfq_drift={qfq_res['historical_drift_count']} alerts={len(alerts)}\n"
    )
    with (logs_dir / "ops_health.log").open("a", encoding="utf8") as f:
        f.write(hb)
    return report


def main():
    ap = argparse.ArgumentParser(description="复权因子历史漂移快照 + 双口径当日报告缺失告警")
    ap.add_argument("--cut", default=None, help="目标交易日 YYYY-MM-DD（默认读 kdata 日历）")
    ap.add_argument("--strict", action="store_true", help="有告警时返回非零退出码")
    args = ap.parse_args()

    cut = args.cut or detect_target_cut()
    rep = run_monitor(cut)
    qd = rep["qfq_drift"]
    print(
        f"[ops_monitor] cut={cut} healthy={rep['healthy']} | "
        f"口径一={rep['reports']['caliber1']['ok']} | 口径二={rep['reports']['caliber2']['ok']} | "
        f"QFQ快照={qd['total_symbols']}只 (新除权={qd['new_exdiv_count']}, 历史漂移={qd['historical_drift_count']})",
        flush=True,
    )
    if not rep["healthy"]:
        print("!" * 76, flush=True)
        for a in rep["alerts"]:
            print(f"[ALERT] {a}", flush=True)
        print(f"告警文件已写入: {LOGS_DIR / f'ALERT_MISSING_REPORT_{cut}.txt'}", flush=True)
        print("!" * 76, flush=True)
        if args.strict:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
