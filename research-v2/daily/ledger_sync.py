#!/usr/bin/env python3
"""口径一前瞻三本账每日同步接线器（防污染加固版：决策时间戳哈希链 + 漏跑逐日补账）。

不修改任何冻结信号定义（signals.py / daily_scan.py / build_report.py / ledger.py）。
由 after_close.py 在每日扫描与报告生成后调用，亦可独立对任意 local_runs/<dir> 幂等运行：
  1. 漏跑缺口检测与逐日补账（quiz/ledger_sync_runs.csv 心跳账本）：
     - 比对上次已同步交易日与当前 cut 之间的全部交易日（基于 market.csv）；
     - 若存在漏跑交易日（gap_days > 0）：
       * 近 15 个交易日窗口内：从 scan_result.json 按时间顺序逐日补录漏跑日的原始信号，
         并按每一漏跑日的真实 T+1 日期（绝不错用 cut 日）逐日补判可执行账；
       * 补录信号在 forward_record.csv 标明 backfill_flag="漏跑补录"，防止混入有效盘前主观 Alpha；
       * 若漏跑超过 15 个交易日（超出 scan_result 窗口），发出严重缺口告警；
       * 任何漏跑均写入 ledger_sync.json、report.html 与 ops_monitor.py 显式告警。
  2. 原始信号账（quiz/raw_signal_ledger.csv）：T 日新确认信号 append-only 永久入账，带 signals.py SHA256；
  3. 逐日回放校验：前日已同步时比对昨日原始账 vs 今日重扫的昨日名单，不一致显式报警；
  4. T+1 可执行判定（quiz/executable_ledger.csv）：按真实交易日逐日判定 可执行/放弃/未成交/等待/取消/待核验
     （含中间除权精确折算与数据报错区分）；
  5. 四组前瞻记录表（quiz/forward_record.csv）与防篡改决策日志（quiz/decision_log.csv）：
     - T 日收盘即建待填行（给足盘前 decision_deadline_open = T+1 09:25 集合竞价出价前 与盘中截止 T+1 15:00），
       T+1 收盘后仅回填客观行情字段（check_date/open_price/exec_status），永不覆盖已落锁主观决策；
     - 仅严格盘前（≤ T+1 09:25）决策计入有效主观 Alpha；盘中（09:25~15:00）决策单列复盘、绝不混入主观 Alpha；
     - 通过 record_decision.py 落盘的决策强制带系统时钟 decision_at + SHA256 哈希链；
     - 每次同步自动审计 forward_record.csv + decision_log.csv，捕捉无时间戳手改、哈希不匹配、
       超时补填与过期未填，并在报告和 ops_monitor 显式告警。
  6. 只读事件/ST 风险核查并注入 report.md / report.html（LEDGER_AUDIT 标记）。

用法：
  python -X utf8 -B research-v2/daily/ledger_sync.py --run <run_dir> [--bars <qfq_parquet_dir>]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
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
DECISION_LOG_CSV = QUIZ_DIR / "decision_log.csv"
SYNC_RUNS_CSV = QUIZ_DIR / "ledger_sync_runs.csv"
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
    "confirm_price", "invalid_price",
    "check_date", "open_price", "exec_status",
    "decision", "reason_tag", "notes",
    "recorded_at",
    "decision_deadline_open", "decision_deadline_close",
    "decision_at", "decision_timing", "decision_sha256",
    "backfill_flag",
]
DECISION_LOG_FIELDS = [
    "seq", "logged_at", "signal_date", "code", "sym", "pattern",
    "decision", "reason_tag", "notes", "decision_at",
    "decision_deadline_open", "decision_deadline_close",
    "decision_timing", "is_amend", "prev_hash", "entry_hash",
]
SYNC_RUNS_FIELDS = [
    "cut", "synced_at", "mode", "raw_added", "exec_added",
    "gap_days", "missed_dates", "uncovered_dates", "definition_hash",
]
SUBJ_FIELDS = [
    "交易日期", "代码", "名称", "方向", "价格", "股数", "形态",
    "止损位", "理由标签", "剩余股数", "备注",
]
VALID_DECISIONS = {"买", "不买", "观察"}
TIMING_PRE_OPEN = "盘前有效"
TIMING_INTRADAY = "盘中单列(不计主观Alpha)"
VALID_TIMINGS_FOR_ALPHA = {TIMING_PRE_OPEN}

_CST = timezone(timedelta(hours=8))


def _now_cst() -> datetime:
    return datetime.now(_CST)


def _parse_iso_dt(val: str) -> datetime | None:
    s = str(val or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_CST)
        return dt
    except ValueError:
        return None


def compute_decision_entry_hash(prev_hash: str, row: dict[str, Any]) -> str:
    payload = "|".join(str(x) for x in [
        prev_hash,
        row.get("signal_date", ""),
        row.get("code", ""),
        row.get("pattern", ""),
        row.get("decision", ""),
        row.get("reason_tag", ""),
        row.get("notes", ""),
        row.get("decision_at", ""),
        row.get("decision_timing", ""),
        row.get("is_amend", "0"),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def next_trading_day(signal_date: str, kdata_dir: Path = KDATA,
                     calendar_dates: list[str] | None = None) -> str:
    """Return the first trading date strictly after signal_date (calendar if available, else next weekday)."""
    s = str(signal_date)[:10]
    dates = list(calendar_dates or [])
    if not dates:
        cal_p = kdata_dir / "_calendar.json"
        if cal_p.is_file():
            try:
                dates = [str(d)[:10] for d in json.loads(cal_p.read_text(encoding="utf8")).get("dates", [])]
            except (OSError, json.JSONDecodeError, TypeError) as exc:
                print(f"[WARN] 读取交易日历失败({cal_p}): {exc}", file=sys.stderr, flush=True)
                dates = []
    after = [d for d in sorted(set(dates)) if d > s]
    if after:
        return after[0]
    # Fallback when signal_date is already the latest date in calendar: next Mon-Fri
    d = date.fromisoformat(s) + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.isoformat()


def decision_deadlines(signal_date: str, kdata_dir: Path = KDATA,
                       calendar_dates: list[str] | None = None,
                       known_check_date: str | None = None) -> tuple[str, str]:
    """Return (deadline_open = T+1 09:25+08:00 before call-auction open print, deadline_close = T+1 15:00+08:00)."""
    t1 = str(known_check_date)[:10] if (known_check_date and len(str(known_check_date)) >= 10) else next_trading_day(
        signal_date, kdata_dir=kdata_dir, calendar_dates=calendar_dates
    )
    return f"{t1}T09:25:00+08:00", f"{t1}T15:00:00+08:00"


def classify_decision_timing(decision_at_iso: str, deadline_open_iso: str,
                             deadline_close_iso: str, backfill_flag: str = "",
                             is_amend: bool = False) -> str:
    """Classify subjective decision timing: ONLY strictly pre-open (<= T+1 09:25) enters valid subjective Alpha.

    Intraday decisions (09:25~15:00) have already seen the T+1 open price and/or intraday price action,
    so they are segregated into `盘中单列(不计主观Alpha)` to prevent intraday lookahead contamination.
    """
    if is_amend:
        return "改判(剔除主观Alpha)"
    dt = _parse_iso_dt(decision_at_iso)
    d_open = _parse_iso_dt(deadline_open_iso)
    d_close = _parse_iso_dt(deadline_close_iso)
    if dt is None or d_open is None or d_close is None:
        return "无时间戳污染(剔除主观Alpha)"
    if dt > d_close:
        return "漏跑补录(剔除主观Alpha)" if backfill_flag else "事后补填(剔除主观Alpha)"
    if backfill_flag:
        return "漏跑补录(剔除主观Alpha)"
    if dt <= d_open:
        return TIMING_PRE_OPEN
    return TIMING_INTRADAY


def _ensure_csv_schema(path: Path, fields: list[str], defaults: dict[str, str] | None = None) -> None:
    """Create CSV with header if absent; losslessly upgrade older header if new audit columns were added."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.stat().st_size == 0:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(fields)
        return
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cur_cols = list(reader.fieldnames or [])
        if cur_cols == fields:
            return
        rows = list(reader)
    defs = defaults or {}
    upgraded = [{c: r.get(c, defs.get(c, "")) for c in fields} for r in rows]
    with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False) as tmp:
        w = csv.DictWriter(tmp, fieldnames=fields)
        w.writeheader()
        w.writerows(upgraded)
        tmp_name = tmp.name
    os.replace(tmp_name, path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _atomic_write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False) as tmp:
        w = csv.DictWriter(tmp, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in fields})
        tmp_name = tmp.name
    os.replace(tmp_name, path)


def ensure_optional_ledgers(forward_path: Path = FORWARD_CSV,
                            subj_path: Path = SUBJ_CSV,
                            decision_log_path: Path = DECISION_LOG_CSV,
                            sync_runs_path: Path = SYNC_RUNS_CSV) -> None:
    """Ensure forward_record, decision_log, sync_runs, and subjective_trades exist with current schema."""
    _ensure_csv_schema(forward_path, FORWARD_FIELDS)
    _ensure_csv_schema(decision_log_path, DECISION_LOG_FIELDS)
    _ensure_csv_schema(sync_runs_path, SYNC_RUNS_FIELDS)
    _ensure_csv_schema(subj_path, SUBJ_FIELDS)


def record_forward_decision(
    signal_date: str,
    code: str,
    pattern: str,
    decision: str,
    reason_tag: str = "",
    notes: str = "",
    amend: bool = False,
    now_dt: datetime | None = None,
    forward_path: Path = FORWARD_CSV,
    decision_log_path: Path = DECISION_LOG_CSV,
    kdata_dir: Path = KDATA,
) -> dict[str, Any]:
    """Stamp a tamper-evident, wall-clock timestamped subjective decision into decision_log + forward_record."""
    ensure_optional_ledgers(forward_path=forward_path, decision_log_path=decision_log_path)
    dec = str(decision or "").strip()
    if dec not in VALID_DECISIONS:
        raise ValueError(f"决策必须为 {sorted(VALID_DECISIONS)} 之一，收到: {decision!r}")
    rtag = str(reason_tag or "").strip()
    if dec in ("买", "不买") and not rtag:
        raise ValueError(f"决策为「{dec}」时必须填写理由标签(--reason)，否则 60 日后无法归因主观直觉")

    norm_pat = L._norm_pattern(pattern)
    norm_code = str(code).strip()
    if norm_code[:2].lower() in ("sh", "sz", "bj"):
        norm_code = norm_code[2:]
    norm_code = norm_code.zfill(6)
    sdate = L._parse_date(signal_date, "signal_date").isoformat()
    key = (sdate, norm_code, norm_pat)

    fwd_rows = _read_csv(forward_path)
    target_idx = None
    for idx, r in enumerate(fwd_rows):
        if (r["signal_date"], r["code"].zfill(6), L._norm_pattern(r["pattern"])) == key:
            target_idx = idx
            break
    if target_idx is None:
        raise KeyError(f"forward_record.csv 中未找到待决信号 {key}（请先确认该信号已通过当日扫描入账）")

    row = dict(fwd_rows[target_idx])
    already_decided = str(row.get("decision", "")).strip() not in ("", "待填")
    if already_decided and not amend:
        raise ValueError(
            f"信号 {key} 已有锁定决策「{row['decision']}」(于 {row.get('decision_at')})，禁止静默覆盖；"
            "若确需记录改判请显式传 amend=True/--amend（改判将永久标为剔除主观Alpha）"
        )

    now = now_dt or _now_cst()
    now_iso = now.isoformat(timespec="seconds")
    d_open = row.get("decision_deadline_open") or ""
    d_close = row.get("decision_deadline_close") or ""
    if not d_open or not d_close:
        d_open, d_close = decision_deadlines(sdate, kdata_dir=kdata_dir, known_check_date=row.get("check_date"))

    timing = classify_decision_timing(
        now_iso, d_open, d_close,
        backfill_flag=str(row.get("backfill_flag", "")),
        is_amend=already_decided and amend,
    )

    log_rows = _read_csv(decision_log_path)
    prev_hash = log_rows[-1]["entry_hash"] if log_rows else "GENESIS"
    seq = len(log_rows) + 1
    log_entry = dict(
        seq=str(seq),
        logged_at=now_iso,
        signal_date=sdate,
        code=norm_code,
        sym=row.get("sym", norm_code),
        pattern=norm_pat,
        decision=dec,
        reason_tag=rtag,
        notes=str(notes or "").strip(),
        decision_at=now_iso,
        decision_deadline_open=d_open,
        decision_deadline_close=d_close,
        decision_timing=timing,
        is_amend="1" if (already_decided and amend) else "0",
        prev_hash=prev_hash,
    )
    entry_hash = compute_decision_entry_hash(prev_hash, log_entry)
    log_entry["entry_hash"] = entry_hash

    with decision_log_path.open("a", encoding="utf-8-sig", newline="") as f:
        csv.DictWriter(f, fieldnames=DECISION_LOG_FIELDS).writerow(log_entry)

    row["decision"] = dec
    row["reason_tag"] = rtag
    row["notes"] = str(notes or "").strip()
    row["decision_deadline_open"] = d_open
    row["decision_deadline_close"] = d_close
    row["decision_at"] = now_iso
    row["decision_timing"] = timing
    row["decision_sha256"] = entry_hash
    fwd_rows[target_idx] = row
    _atomic_write_csv(forward_path, FORWARD_FIELDS, fwd_rows)

    return dict(
        key=key, decision=dec, reason_tag=rtag, decision_at=now_iso,
        decision_timing=timing, entry_hash=entry_hash, seq=seq,
        is_valid_for_alpha=timing in VALID_TIMINGS_FOR_ALPHA,
    )


def audit_forward_decisions(forward_path: Path = FORWARD_CSV,
                            decision_log_path: Path = DECISION_LOG_CSV,
                            sync_runs_path: Path = SYNC_RUNS_CSV,
                            now_dt: datetime | None = None,
                            kdata_dir: Path = KDATA,
                            calendar_dates: list[str] | None = None) -> dict[str, Any]:
    """Strictly recompute timing, backfill status, deadlines, and hash-chain integrity on every row.

    Zero trust in CSV text cells: even if someone edits `decision_timing`, `backfill_flag`,
    `decision_deadline_*`, or `notes` directly in Excel while leaving `decision_sha256` intact,
    recomputation catches the tampering and refuses to count it in `valid_alpha`.
    """
    now = now_dt or _now_cst()
    fwd_rows = _read_csv(forward_path)
    log_rows = _read_csv(decision_log_path)
    run_rows = _read_csv(sync_runs_path) if sync_runs_path and sync_runs_path.is_file() else []
    backfilled_cuts = {r["cut"] for r in run_rows if r.get("mode") in ("backfilled_gap", "uncovered_gap")}

    # 1. Verify append-only decision_log hash chain & monotonic timestamps
    chain_errors: list[str] = []
    prev_h = "GENESIS"
    prev_ts: datetime | None = None
    latest_log_by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for idx, lr in enumerate(log_rows, 1):
        exp_h = compute_decision_entry_hash(prev_h, lr)
        if lr.get("prev_hash") != prev_h or lr.get("entry_hash") != exp_h:
            chain_errors.append(f"decision_log 第 {idx} 行哈希链断裂（疑似篡改或删除历史行）")
        cur_ts = _parse_iso_dt(lr.get("logged_at", ""))
        if cur_ts is None:
            chain_errors.append(f"decision_log 第 {idx} 行缺少有效 logged_at 时间戳")
        elif prev_ts is not None and cur_ts < prev_ts:
            chain_errors.append(f"decision_log 第 {idx} 行时间戳倒退({lr.get('logged_at')} < 前行)")
        if cur_ts is not None:
            prev_ts = cur_ts
        prev_h = lr.get("entry_hash", "")
        k = (lr.get("signal_date", ""), str(lr.get("code", "")).zfill(6), lr.get("pattern", ""))
        latest_log_by_key[k] = lr

    # 2. Audit & RECOMPUTE every row in forward_record.csv against decision_log + deadlines + sync_runs
    valid_alpha = 0
    intraday_separate = 0
    quarantined = 0
    pending_open = 0
    pending_expired = 0
    untimestamped: list[str] = []
    tampered: list[str] = []

    for r in fwd_rows:
        sdate = r.get("signal_date", "")
        k = (sdate, str(r.get("code", "")).zfill(6), r.get("pattern", ""))
        k_str = f"{k[0]} {k[1]} {k[2]}"
        dec = str(r.get("decision", "")).strip()
        bf_cell = str(r.get("backfill_flag", "")).strip()
        is_bf_truth = bool(bf_cell) or (sdate in backfilled_cuts)

        if sdate in backfilled_cuts and not bf_cell:
            tampered.append(f"{k_str}: 信号日 {sdate} 属漏跑补录日，但 forward_record.backfill_flag 被清空（疑似手改）")

        d_open_cell = str(r.get("decision_deadline_open", "")).strip()
        d_close_cell = str(r.get("decision_deadline_close", "")).strip()
        d_close_dt = _parse_iso_dt(d_close_cell)
        if dec in ("", "待填"):
            if d_close_dt is not None and now > d_close_dt:
                pending_expired += 1
            else:
                pending_open += 1
            continue

        dec_at = str(r.get("decision_at", "")).strip()
        dec_hash = str(r.get("decision_sha256", "")).strip()
        timing_cell = str(r.get("decision_timing", "")).strip()

        if not dec_at or _parse_iso_dt(dec_at) is None:
            untimestamped.append(f"{k_str}: 已填决策「{dec}」但缺少 decision_at 时间戳")
            quarantined += 1
            continue

        lr = latest_log_by_key.get(k)
        if lr is None or not dec_hash or lr.get("entry_hash") != dec_hash:
            tampered.append(f"{k_str}: 决策未通过 record_decision.py 签章或哈希与 decision_log 不符（疑似手工直改CSV）")
            quarantined += 1
            continue

        # Cross-check ALL signed fields (not just decision/reason/decision_at!)
        mismatched_cols = [
            col for col in ("decision", "reason_tag", "notes", "decision_at",
                            "decision_deadline_open", "decision_deadline_close", "decision_timing")
            if str(lr.get(col, "")).strip() != str(r.get(col, "")).strip()
        ]
        if mismatched_cols:
            tampered.append(
                f"{k_str}: forward_record 字段 {','.join(mismatched_cols)} 与 decision_log 签章记录不一致（疑似手改）"
            )
            quarantined += 1
            continue

        # Recompute deadlines & timing independently from immutable signal_date + decision_at!
        exp_open, exp_close = decision_deadlines(
            sdate, kdata_dir=kdata_dir, calendar_dates=calendar_dates,
            known_check_date=r.get("check_date") or None,
        )
        d_open_dt = _parse_iso_dt(d_open_cell)
        exp_open_dt = _parse_iso_dt(exp_open)
        exp_close_dt = _parse_iso_dt(exp_close)
        # Signed deadlines cannot be forged later than true T+1 09:25 / 15:00 (or actual check_date if suspended)
        if d_open_dt is None or exp_open_dt is None or d_open_dt > exp_open_dt:
            tampered.append(f"{k_str}: decision_deadline_open={d_open_cell} 晚于真实盘前截止 {exp_open}（疑似放宽盘前截止）")
            quarantined += 1
            continue
        if d_close_dt is None or exp_close_dt is None or d_close_dt > exp_close_dt:
            tampered.append(f"{k_str}: decision_deadline_close={d_close_cell} 晚于真实收盘截止 {exp_close}（疑似放宽截止）")
            quarantined += 1
            continue

        recomputed_timing = classify_decision_timing(
            dec_at, d_open_cell, d_close_cell,
            backfill_flag="漏跑补录" if is_bf_truth else "",
            is_amend=(lr.get("is_amend") == "1"),
        )
        if recomputed_timing != timing_cell or recomputed_timing != str(lr.get("decision_timing", "")).strip():
            tampered.append(
                f"{k_str}: 表格 timing='{timing_cell}' 与重算结果 '{recomputed_timing}' 不符（拒绝计入主观Alpha）"
            )
            quarantined += 1
            continue

        if recomputed_timing in VALID_TIMINGS_FOR_ALPHA and not is_bf_truth:
            valid_alpha += 1
        elif recomputed_timing == TIMING_INTRADAY and not is_bf_truth:
            intraday_separate += 1
        else:
            quarantined += 1

    integrity_ok = (not chain_errors) and (not untimestamped) and (not tampered)
    return dict(
        total=len(fwd_rows),
        valid_alpha=valid_alpha,
        intraday_separate=intraday_separate,
        quarantined=quarantined,
        pending_open=pending_open,
        pending_expired=pending_expired,
        chain_valid=not chain_errors,
        chain_errors=chain_errors,
        untimestamped_count=len(untimestamped),
        untimestamped=untimestamped,
        tampered_count=len(tampered),
        tampered=tampered,
        integrity_ok=integrity_ok,
    )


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
                        qfq_cache: Path = QFQ_CACHE,
                        bar_max_cut: str | None = None,
                        is_backfill_day: bool = False) -> list[dict[str, Any]]:
    """Build T+1 executable adjudication rows for all pending signals strictly on trading day `cut`.

    When adjudicating an intermediate missed day (`cut < bar_max_cut`), re-anchors QFQ prices into
    `cut`'s exact trading-day price coordinates so opening price, prev_close, and invalid_price match
    what actually traded on day `cut` (even if an ex-dividend occurred either before or after `cut`).
    """
    check_ts = pd.Timestamp(cut).normalize()
    load_cut = bar_max_cut or cut
    cov = coverage or {}
    out = []
    for p in pending_rows:
        sig_date = str(p["signal_date"])[:10]
        if sig_date >= cut:
            continue
        sym = str(p["sym"])
        inv_raw = float(p["invalid_price"])
        cov_st = str(cov.get(sym, ""))

        # coverage.json reflects only the latest run day; do not misapply today's timeout to an earlier backfill day
        if not is_backfill_day and cov_st.startswith("error"):
            out.append(dict(
                signal_date=sig_date, code=p["code"], sym=sym, name=p["name"], pattern=p["pattern"],
                check_date=cut, status="待核验", open_price=None, invalid_price=inv_raw,
                reason=f"行情/复权读取异常({cov_st[:80]})，不判停牌或可执行",
            ))
            continue

        df_qfq = _load_qfq_bar_df(sym, load_cut, bars_dir=bars_dir, kdata_dir=kdata_dir, qfq_cache=qfq_cache)
        df_raw = _load_raw_bar_df(sym, load_cut, kdata_dir=kdata_dir)
        if df_qfq is None and df_raw is None:
            out.append(dict(
                signal_date=sig_date, code=p["code"], sym=sym, name=p["name"], pattern=p["pattern"],
                check_date=cut, status="待核验", open_price=None, invalid_price=inv_raw,
                reason="本地未找到该股日线数据",
            ))
            continue

        df_use = df_qfq if df_qfq is not None else df_raw
        hit = df_use.loc[df_use["date"] == check_ts]
        if hit.empty:
            out.append(dict(
                signal_date=sig_date, code=p["code"], sym=sym, name=p["name"], pattern=p["pattern"],
                check_date=cut, open_price=None, invalid_price=inv_raw,
                suspended=True, wait_days=int(p.get("wait_days", 0)) + 1,
            ))
            continue

        idx = int(hit.index[0])
        # Re-anchor QFQ bar series into day-`cut` actual trading coordinates when raw bar is available
        scale_day = 1.0
        if df_qfq is not None and df_raw is not None:
            rd = df_raw.loc[df_raw["date"] == check_ts]
            if not rd.empty:
                qc_d = float(df_qfq["close"].iloc[idx])
                rc_d = float(rd["close"].iloc[0])
                if qc_d > 0 and rc_d > 0:
                    scale_day = rc_d / qc_d

        o = float(df_use["open"].iloc[idx]) * scale_day
        h = float(df_use["high"].iloc[idx]) * scale_day
        l = float(df_use["low"].iloc[idx]) * scale_day
        prev_close = float(df_use["close"].iloc[idx - 1]) * scale_day if idx > 0 else np.nan
        lu = is_one_word_limit_up(sym, check_ts, o, h, l, prev_close)

        # Exact coordinate consistency check if corporate action occurred between signal_date and `cut`
        inv_adj = inv_raw
        extra_note = ""
        if df_qfq is not None and df_raw is not None:
            sig_ts = pd.Timestamp(sig_date).normalize()
            rq = df_qfq.loc[df_qfq["date"] == sig_ts]
            rr = df_raw.loc[df_raw["date"] == sig_ts]
            if not rq.empty and not rr.empty:
                cq = float(rq["close"].iloc[0]) * scale_day
                cr = float(rr["close"].iloc[0])
                if cq > 0 and cr > 0 and abs(cq / cr - 1.0) > 1e-4:
                    ratio = cq / cr
                    inv_adj = inv_raw * ratio
                    extra_note = f"（期间除权调整因子{ratio:.6f}，失效位{inv_raw:.4f}→{inv_adj:.4f}）"

        if is_backfill_day:
            extra_note += f"（漏跑补判真实T+1日{cut}）"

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


def sync_forward_record(
    raw_path: Path,
    exec_path: Path,
    forward_path: Path = FORWARD_CSV,
    kdata_dir: Path = KDATA,
    calendar_dates: list[str] | None = None,
    backfilled_dates: set[str] | None = None,
) -> dict[str, int]:
    """Create T-day pending rows immediately after close (so pre-open decisions are possible!)
    and update ONLY machine market-fact columns (check_date, open_price, exec_status) on T+1+
    without EVER mutating stamped human decisions.
    """
    _ensure_csv_schema(forward_path, FORWARD_FIELDS)
    raw_rows = L._read_rows(str(raw_path), L.RAW_FIELDS)
    exec_rows = L._read_rows(str(exec_path), L.EXEC_FIELDS)

    # Latest executable adjudication row per signal key
    latest_exec: dict[tuple[str, str, str], dict[str, str]] = {}
    for er in exec_rows:
        latest_exec[L._key(er)] = er

    fwd_rows = _read_csv(forward_path)
    idx_by_key = {(r["signal_date"], r["code"].zfill(6), r["pattern"]): i for i, r in enumerate(fwd_rows)}
    bf_set = backfilled_dates or set()

    added = 0
    updated_facts = 0
    now_s = _now_cst().isoformat(timespec="seconds")

    for rr in raw_rows:
        k = L._key(rr)
        er = latest_exec.get(k)
        sdate = rr["signal_date"]
        known_chk = er["check_date"] if er else None
        d_open, d_close = decision_deadlines(
            sdate, kdata_dir=kdata_dir, calendar_dates=calendar_dates, known_check_date=known_chk
        )

        if k not in idx_by_key:
            new_row = dict(
                signal_date=sdate,
                code=rr["code"],
                sym=rr["sym"],
                name=rr["name"],
                pattern=rr["pattern"],
                confirm_price=rr.get("confirm_price", ""),
                invalid_price=er["invalid_price"] if er else rr.get("invalid_price", ""),
                check_date=er["check_date"] if er else "",
                open_price=er["open_price"] if er else "",
                exec_status=er["status"] if er else "待T+1核验",
                decision="待填",
                reason_tag="",
                notes="",
                recorded_at=now_s,
                decision_deadline_open=d_open,
                decision_deadline_close=d_close,
                decision_at="",
                decision_timing="",
                decision_sha256="",
                backfill_flag="漏跑补录" if sdate in bf_set else "",
            )
            idx_by_key[k] = len(fwd_rows)
            fwd_rows.append(new_row)
            added += 1
        else:
            # Update ONLY objective market-adjudicated fields; never overwrite human decision/timestamp/hash!
            row = fwd_rows[idx_by_key[k]]
            changed = False
            if not row.get("decision_deadline_open") or not row.get("decision_deadline_close"):
                row["decision_deadline_open"] = d_open
                row["decision_deadline_close"] = d_close
                changed = True
            if er is not None:
                for col, val in [
                    ("check_date", er["check_date"]),
                    ("open_price", er["open_price"]),
                    ("exec_status", er["status"]),
                    ("invalid_price", er["invalid_price"]),
                ]:
                    if row.get(col, "") != val:
                        row[col] = val
                        changed = True
            if changed:
                updated_facts += 1

    if added > 0 or updated_facts > 0:
        _atomic_write_csv(forward_path, FORWARD_FIELDS, fwd_rows)

    return dict(added=added, updated_facts=updated_facts, total=len(fwd_rows))


def _record_sync_run(sync_runs_path: Path, row: dict[str, Any]) -> None:
    _ensure_csv_schema(sync_runs_path, SYNC_RUNS_FIELDS)
    existing = _read_csv(sync_runs_path)
    if any(r["cut"] == str(row["cut"]) for r in existing):
        return
    with sync_runs_path.open("a", encoding="utf-8-sig", newline="") as f:
        csv.DictWriter(f, fieldnames=SYNC_RUNS_FIELDS).writerow({c: row.get(c, "") for c in SYNC_RUNS_FIELDS})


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
    if rep.get("skipped_reason"):
        rep_badge = f"已补录（{rep['skipped_reason']}）"
        rep_color, rep_bg = "#b45309", "#fef3c7"
    elif rep["consistent"]:
        rep_badge = "一致"
        rep_color, rep_bg = "#166534", "#dcfce7"
    else:
        rep_badge = f"报警（差异 {len(rep['differences'])} 项）"
        rep_color, rep_bg = "#b91c1c", "#fee2e2"

    da = summary.get("decision_audit") or {}
    gap_days = int(summary.get("gap_days", 0) or 0)
    gap_alert = str(summary.get("gap_alert", "") or "")

    ev_items = summary.get("event_risks") or []
    ev_sum = summary.get("event_risk_summary") or ER.summarize_event_check(ev_items)
    ev_warn = [x for x in ev_items if x["flags"]]
    ev_status_label = ev_sum.get("status_label", "未知")
    md_lines = [
        "---",
        "",
        "## 前瞻三本账同步、防篡改决策审计与事件/ST风险提示（只读核查，定义冻结未改）",
        "",
        f"- 截止日：`{summary['cut']}` | `signals.py` 指纹：`{summary['definition_hash'][:16]}...`",
        f"- **原始信号账（`quiz/raw_signal_ledger.csv`）**：当日新入账 **{summary['raw_added']}** 笔（漏跑补录 {summary.get('raw_backfilled', 0)}，幂等跳过 {summary['raw_skipped']}，累计 {summary['raw_total']} 笔）",
        f"- **可执行账（`quiz/executable_ledger.csv`）**：新判 T+1 **{summary['exec_added']}** 笔（其中漏跑日真实T+1补判 {summary.get('exec_backfilled', 0)}，待核验 {summary['exec_verify']}，仍待判 {summary['pending_after']} 笔）",
        f"- **前瞻四组表与决策时间戳审计（`quiz/forward_record.csv` + `decision_log.csv`）**：新增待填 **{summary['forward_added']}** 笔（累计 {summary['forward_total']} 笔）| 有效盘前Alpha(≤T+1 09:25) **{da.get('valid_alpha', 0)}** 笔 / 盘中单列(不计Alpha) **{da.get('intraday_separate', 0)}** 笔 / 待填未过期 **{da.get('pending_open', 0)}** 笔 / 过期未填 **{da.get('pending_expired', 0)}** 笔 / 剔除污染 **{da.get('quarantined', 0)}** 笔 | 哈希链：**{'完整' if da.get('integrity_ok', True) else '⚠️ 异常'}**",
        f"- **逐日回放校验（比对 `{summary['prev_cut'] or '无前日'}`）**：**{rep_badge}**（共同 {rep['common']} 笔，昨日有今日无 {len(rep['only_in_yesterday'])}，今日多出 {len(rep['only_in_today'])}，字段差异 {len(rep['field_differences'])}）",
        f"- **事件 / ST 风险扫描**：核查状态 **{ev_status_label}** | 共检查候选 **{len(ev_items)}** 只，触发风险/注意提示 **{len(ev_warn)}** 只（只作提示，不改冻结名单）",
        "- **记录主观决策（强制带系统时间戳与哈希链）**：`python -X utf8 -B research-v2/daily/record_decision.py --list`",
    ]
    if ev_sum.get("degraded"):
        md_lines.append(
            f"- **⚠️ 事件在线核查降级提示**：{ev_status_label}（未完整联网核查的标的不能视为“已排除解禁/减持公告风险”，请人工复核）"
        )
    if gap_days > 0 or gap_alert:
        md_lines.append(f"- **⚠️ 漏跑缺口告警**：{gap_alert}")
    if not da.get("integrity_ok", True):
        errs = (da.get("chain_errors") or []) + (da.get("untimestamped") or []) + (da.get("tampered") or [])
        md_lines.append(f"- **⚠️ 决策账本完整性告警**：{'；'.join(errs[:5])}")

    if ev_warn:
        md_lines += ["", "| 代码 | 名称 | 形态 | 核查状态 | 风险等级 | 风险提示（解禁/减持/业绩雷/ST/低流动性） |", "|---|---|---|---|---|---|"]
        for x in ev_warn:
            md_lines.append(
                f"| `{x['sym']}` | {x['name']} | {x.get('form','')} | {x.get('online_status','未知')} | **{x['risk_level']}** | {'；'.join(x['flags'])} |"
            )
    md_block = "\n".join(md_lines)

    warn_banners = []
    if ev_sum.get("degraded"):
        warn_banners.append(
            f"<div style='margin:6px 0;padding:8px 10px;background:#fffbeb;border-left:4px solid #d97706;color:#92400e;'>"
            f"<b>⚠️ 事件在线核查未完整完成：</b>{html.escape(ev_status_label)}（离线/失败标的的解禁与减持公告尚未核查，请勿误判为干净）</div>"
        )
    if gap_days > 0 or gap_alert:
        warn_banners.append(f"<div style='margin:6px 0;padding:8px 10px;background:#fef2f2;border-left:4px solid #dc2626;color:#991b1b;'><b>⚠️ 漏跑缺口告警：</b>{html.escape(gap_alert)}</div>")
    if not da.get("integrity_ok", True):
        errs = (da.get("chain_errors") or []) + (da.get("untimestamped") or []) + (da.get("tampered") or [])
        warn_banners.append(f"<div style='margin:6px 0;padding:8px 10px;background:#fef2f2;border-left:4px solid #dc2626;color:#991b1b;'><b>⚠️ 决策账本完整性告警：</b>{html.escape('；'.join(errs[:5]))}</div>")

    ev_html = ""
    if ev_warn:
        erows = "".join(
            f"<tr><td style='padding:4px 8px;border-bottom:1px solid #e2e8f0;'><code>{html.escape(x['sym'])}</code> {html.escape(x['name'])}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #e2e8f0;'>{html.escape(str(x.get('form','')))}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #e2e8f0;'>{html.escape(str(x.get('online_status','未知')))}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #e2e8f0;font-weight:700;color:{'#b91c1c' if x['risk_level']=='高风险' else '#b45309'};'>{html.escape(x['risk_level'])}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #e2e8f0;'>{html.escape('；'.join(x['flags']))}</td></tr>"
            for x in ev_warn
        )
        ev_html = (
            "<table style='width:100%;border-collapse:collapse;margin-top:8px;font-size:12px;'>"
            "<thead><tr style='background:#f1f5f9;'><th style='text-align:left;padding:4px 8px;'>标的</th>"
            "<th style='text-align:left;padding:4px 8px;'>形态</th><th style='text-align:left;padding:4px 8px;'>核查状态</th>"
            "<th style='text-align:left;padding:4px 8px;'>等级</th>"
            "<th style='text-align:left;padding:4px 8px;'>风险提示（只读，不改定义）</th></tr></thead>"
            f"<tbody>{erows}</tbody></table>"
        )

    da_badge = "完整" if da.get("integrity_ok", True) else "⚠️ 异常"
    da_bg = "#dcfce7" if da.get("integrity_ok", True) else "#fee2e2"
    da_col = "#166534" if da.get("integrity_ok", True) else "#b91c1c"
    ev_bg = "#fef3c7" if ev_sum.get("degraded") else "#dcfce7"
    ev_col = "#92400e" if ev_sum.get("degraded") else "#166534"
    html_block = f"""<div style="margin:18px 0;padding:14px 18px;border:1px solid #cbd5e1;border-radius:10px;background:#f8fafc;font-family:'Microsoft YaHei',sans-serif;font-size:13px;line-height:1.6;">
  <div style="font-weight:700;font-size:15px;margin-bottom:8px;color:#0f172a;">
    前瞻三本账同步、决策时间戳审计与事件/ST风险提示（冻结定义未改）
    <span style="display:inline-block;margin-left:8px;padding:2px 8px;border-radius:999px;font-size:12px;background:{rep_bg};color:{rep_color};">回放：{html.escape(rep_badge)}</span>
    <span style="display:inline-block;margin-left:6px;padding:2px 8px;border-radius:999px;font-size:12px;background:{da_bg};color:{da_col};">决策哈希链：{da_badge}</span>
    <span style="display:inline-block;margin-left:6px;padding:2px 8px;border-radius:999px;font-size:12px;background:{ev_bg};color:{ev_col};">事件核查：{html.escape(ev_status_label)}</span>
  </div>
  {''.join(warn_banners)}
  <div>截止日 <code>{html.escape(summary['cut'])}</code> · <code>signals.py</code> 哈希 <code>{html.escape(summary['definition_hash'][:16])}</code></div>
  <div>• 原始信号账（<code>quiz/raw_signal_ledger.csv</code>）：今日新增 <b>{summary['raw_added']}</b> 笔（漏跑补录 {summary.get('raw_backfilled', 0)}，幂等跳过 {summary['raw_skipped']}，累计 {summary['raw_total']} 笔）</div>
  <div>• 可执行账（<code>quiz/executable_ledger.csv</code>）：新判 T+1 <b>{summary['exec_added']}</b> 笔（补判漏跑日 {summary.get('exec_backfilled', 0)}，待核验 {summary['exec_verify']}，仍待判 {summary['pending_after']} 笔）</div>
  <div>• 四组前瞻表（<code>quiz/forward_record.csv</code>）：新增待填 <b>{summary['forward_added']}</b> 笔（累计 {summary['forward_total']}） · 有效盘前Alpha(≤09:25) <b>{da.get('valid_alpha', 0)}</b> · 盘中单列(不计Alpha) <b>{da.get('intraday_separate', 0)}</b> · 待填未过期 <b>{da.get('pending_open', 0)}</b> · 过期未填 <b>{da.get('pending_expired', 0)}</b> · 剔除污染 <b>{da.get('quarantined', 0)}</b></div>
  <div>• 昨日回放（<code>{html.escape(str(summary['prev_cut'] or '无前日'))}</code>）：共同 {rep['common']} / 昨日有今日无 {len(rep['only_in_yesterday'])} / 今日多出 {len(rep['only_in_today'])} / 字段差异 {len(rep['field_differences'])}</div>
  <div>• 事件/ST风险核查：<b>{html.escape(ev_status_label)}</b> · 检查近期候选 <b>{len(ev_items)}</b> 只，触发提示 <b>{len(ev_warn)}</b> 只（限售解禁/减持/业绩雷/ST/低流动性）</div>
  <div style="margin-top:6px;font-size:12px;color:#475569;">决策登记命令（强制打系统时间戳并写入防篡改 <code>decision_log.csv</code>）：<code>python -X utf8 -B research-v2/daily/record_decision.py --list</code></div>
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
             decision_log_path: Path = DECISION_LOG_CSV,
             sync_runs_path: Path = SYNC_RUNS_CSV,
             kdata_dir: Path = KDATA,
             qfq_cache: Path = QFQ_CACHE,
             inject_report: bool = True,
             check_online: bool = True,
             now_dt: datetime | None = None) -> dict[str, Any]:
    scan_res = json.loads((run_dir / "scan_result.json").read_text(encoding="utf8"))
    cut = str(scan_res["cut"])[:10]
    cov_p = run_dir / "coverage.json"
    coverage = json.loads(cov_p.read_text(encoding="utf8")) if cov_p.is_file() else {}

    L.ensure_ledgers(str(raw_path), str(exec_path))
    ensure_optional_ledgers(
        forward_path=forward_path, subj_path=subj_path,
        decision_log_path=decision_log_path, sync_runs_path=sync_runs_path,
    )
    dhash = L.definition_hash()

    # Load trading calendar up to cut from market.csv (exact trading days!)
    mkt_dates: list[str] = []
    mkt_p = run_dir / "market.csv"
    if mkt_p.is_file():
        mkt_dates = sorted(
            d for d in pd.read_csv(mkt_p, usecols=["date"])["date"].astype(str).str[:10].unique()
            if d <= cut
        )
    if cut not in mkt_dates:
        mkt_dates = sorted(set(mkt_dates) | {cut})
    earlier_mkt = [d for d in mkt_dates if d < cut]
    prev_cut = earlier_mkt[-1] if earlier_mkt else None

    # 1. Detect missed trading days using append-only sync heartbeat ledger (ledger_sync_runs.csv)
    prior_runs = _read_csv(sync_runs_path)
    synced_before = {r["cut"] for r in prior_runs if r.get("cut") and r["cut"] < cut}
    last_synced_cut = max(synced_before) if synced_before else None

    missed_dates = [d for d in mkt_dates if last_synced_cut is not None and last_synced_cut < d < cut]
    scan_window_start = mkt_dates[-15] if len(mkt_dates) >= 15 else mkt_dates[0]
    recoverable_missed = [d for d in missed_dates if d >= scan_window_start]
    uncovered_missed = [d for d in missed_dates if d < scan_window_start]

    # 2. Replay check against previous trading day BEFORE any backfill modifies raw_signal_ledger!
    raw_before_rows = L._read_rows(str(raw_path), L.RAW_FIELDS)
    if prev_cut and prev_cut in synced_before:
        yest_raw = [r for r in raw_before_rows if r["signal_date"] == prev_cut]
        today_rescan = L.extract_new_signals(scan_res, cut=prev_cut)
        replay = L.replay_check(yest_raw, today_rescan)
    elif prev_cut and prev_cut in missed_dates:
        replay = L.replay_check([], [])
        replay["skipped_reason"] = f"前日{prev_cut}漏跑，已补录并触发缺口告警"
    elif prev_cut:
        # First-day bootstrap (prev_cut predates ledger_sync_runs heartbeat): compare cleanly against existing raw rows
        yest_raw = [r for r in raw_before_rows if r["signal_date"] == prev_cut]
        today_rescan = L.extract_new_signals(scan_res, cut=prev_cut)
        replay = L.replay_check(yest_raw, today_rescan) if yest_raw else L.replay_check([], [])
    else:
        replay = L.replay_check([], [])

    # 3. Chronological day-by-day raw ingestion + EXACT-DATE T+1 adjudication!
    # Also cover any old pending raw signals that missed an earlier T+1 day even if sync_runs was just bootstrapped
    pending_init = L.pending_executable(str(raw_path), str(exec_path))
    exec_init = L._read_rows(str(exec_path), L.EXEC_FIELDS)
    last_chk_by_key: dict[tuple[str, str, str], str] = {}
    for er in exec_init:
        k = L._key(er)
        if k not in last_chk_by_key or er["check_date"] > last_chk_by_key[k]:
            last_chk_by_key[k] = er["check_date"]

    extra_t1_dates: set[str] = set()
    for p in pending_init:
        k = L._key(p)
        anchor = last_chk_by_key.get(k, p["signal_date"])
        for d in mkt_dates:
            if anchor < d < cut:
                extra_t1_dates.add(d)

    t1_catchup_dates = sorted(set(recoverable_missed) | extra_t1_dates)
    days_to_process = t1_catchup_dates + [cut]
    recoverable_set = set(recoverable_missed)

    raw_added_today = 0
    raw_skipped_today = 0
    raw_backfilled = 0
    exec_added_total = 0
    exec_backfilled = 0
    exec_skipped_dup = 0
    exec_skipped_term = 0
    exec_verify = 0
    now_iso = (now_dt or _now_cst()).isoformat(timespec="seconds")

    for d in days_to_process:
        is_bf_day = d < cut
        # (a) Ingest raw signals for `cut` OR for any recoverable missed trading day
        day_raw_added = 0
        if d == cut or d in recoverable_set:
            day_sigs = L.extract_new_signals(scan_res, cut=d)
            r_res = L.append_raw(day_sigs, recorded_at=now_iso, definition_hash_value=dhash, path=str(raw_path))
            day_raw_added = len(r_res["added"])
            if d == cut:
                raw_added_today += day_raw_added
                raw_skipped_today += len(r_res["skipped_duplicates"])
            else:
                raw_backfilled += day_raw_added

        # (b) Adjudicate all currently pending raw signals strictly on trading day `d`!
        pending_now = L.pending_executable(str(raw_path), str(exec_path))
        t1_inputs = evaluate_pending_t1(
            pending_now, cut=d, coverage=coverage,
            bars_dir=bars_dir, kdata_dir=kdata_dir, qfq_cache=qfq_cache,
            bar_max_cut=cut, is_backfill_day=is_bf_day,
        )
        e_res = L.append_executable(t1_inputs, recorded_at=now_iso, definition_hash_value=dhash, path=str(exec_path))
        day_exec_added = len(e_res["added"])
        exec_added_total += day_exec_added
        if is_bf_day:
            exec_backfilled += day_exec_added
        exec_skipped_dup += len(e_res["skipped_duplicates"])
        exec_skipped_term += len(e_res["skipped_terminal"])
        exec_verify += len(e_res["pending_verification"])

        # (c) Record heartbeat for backfilled missed day
        if d in recoverable_set:
            _record_sync_run(sync_runs_path, dict(
                cut=d, synced_at=now_iso, mode="backfilled_gap",
                raw_added=day_raw_added, exec_added=day_exec_added,
                gap_days=len(missed_dates), missed_dates=";".join(missed_dates),
                uncovered_dates=";".join(uncovered_missed), definition_hash=dhash,
            ))

    for ud in uncovered_missed:
        _record_sync_run(sync_runs_path, dict(
            cut=ud, synced_at=now_iso, mode="uncovered_gap",
            raw_added=0, exec_added=0,
            gap_days=len(missed_dates), missed_dates=";".join(missed_dates),
            uncovered_dates=";".join(uncovered_missed), definition_hash=dhash,
        ))

    # Persistent unresolved >14-day uncovered gaps across ALL historical runs (never goes silent next day!)
    all_sync_runs = _read_csv(sync_runs_path)
    uncovered_ever = {r["cut"] for r in all_sync_runs if r.get("mode") == "uncovered_gap"}
    resolved_ever = {r["cut"] for r in all_sync_runs if r.get("mode") == "resolved_gap"}
    unresolved_uncovered = sorted(uncovered_ever - resolved_ever)

    gap_days = len(missed_dates)
    gap_parts = []
    if uncovered_missed:
        gap_parts.append(
            f"本次严重缺口：漏跑 {gap_days} 个交易日({missed_dates[0]}~{missed_dates[-1]})，"
            f"其中 {len(uncovered_missed)} 日({uncovered_missed[0]}~{uncovered_missed[-1]})超出近15日扫描窗口无法自动补录！"
        )
    elif recoverable_missed:
        gap_parts.append(
            f"漏跑 {gap_days} 个交易日({recoverable_missed[0]}~{recoverable_missed[-1]})，"
            f"已自动补录原始信号 {raw_backfilled} 笔、按真实逐日T+1补判 {exec_backfilled} 笔（补录信号已标注剔除主观Alpha）"
        )
    if unresolved_uncovered and (set(unresolved_uncovered) != set(uncovered_missed) or not gap_parts):
        gap_parts.append(
            f"持续未解决历史缺口：共 {len(unresolved_uncovered)} 个交易日({unresolved_uncovered[0]}~{unresolved_uncovered[-1]})超出15日窗口尚未补账，"
            "请人工历史重跑补录并在 ledger_sync_runs.csv 登记 resolved_gap 后才解除告警！"
        )
    gap_alert = "；".join(gap_parts)

    _record_sync_run(sync_runs_path, dict(
        cut=cut, synced_at=now_iso,
        mode="normal_after_gap" if gap_days > 0 else "normal",
        raw_added=raw_added_today, exec_added=exec_added_total - exec_backfilled,
        gap_days=gap_days, missed_dates=";".join(missed_dates),
        uncovered_dates=";".join(uncovered_missed), definition_hash=dhash,
    ))

    all_raw_rows = L._read_rows(str(raw_path), L.RAW_FIELDS)
    pending_after = L.pending_executable(str(raw_path), str(exec_path))

    # 4. Sync forward_record.csv (T-day immediate creation + T+1 fact update, preserving human decisions)
    fwd_res = sync_forward_record(
        raw_path, exec_path, forward_path=forward_path,
        kdata_dir=kdata_dir, calendar_dates=mkt_dates,
        backfilled_dates=recoverable_set,
    )
    decision_audit = audit_forward_decisions(
        forward_path=forward_path, decision_log_path=decision_log_path,
        sync_runs_path=sync_runs_path, now_dt=now_dt,
        kdata_dir=kdata_dir, calendar_dates=mkt_dates,
    )

    # 5. Read-only Event / ST / Unlock / Notice risk check on BOTH confirmed AND top forming candidates
    cand_for_ev = []
    for key, flab in [("platform_sig", "平台"), ("vcp_sig", "VCP"), ("trough_sig", "trough")]:
        for r in scan_res.get(key) or []:
            cand_for_ev.append(dict(sym=r["sym"], name=r.get("name", ""), form=flab))
    # Include top forming watchlists displayed in report.html (trough_form top 8 + valid-band platform_forming top 8)
    for r in (scan_res.get("trough_form") or [])[:8]:
        cand_for_ev.append(dict(sym=r["sym"], name=r.get("name", ""), form="trough形成中"))
    pform_all = scan_res.get("platform_forming") or []
    pform_valid = [r for r in pform_all if float(r.get("P", 0) or 0) > 0 and float(r.get("close_t0", 0) or 0) > float(r.get("P", 0)) / 0.97]
    for r in (pform_valid[:8] if pform_valid else pform_all[:5]):
        cand_for_ev.append(dict(sym=r["sym"], name=r.get("name", ""), form="平台形成中"))
    # Include today's stand-follow triggers if psf_v2.json is present in run_dir
    psf_p = run_dir / "psf_v2.json"
    if psf_p.is_file():
        try:
            psf_obj = json.loads(psf_p.read_text(encoding="utf8"))
            for r in (psf_obj.get("new_triggers") or [])[:10]:
                cand_for_ev.append(dict(sym=r["sym"], name=r.get("name", ""), form="站稳跟随"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[WARN] 读取 psf_v2.json 失败({psf_p}): {exc}", file=sys.stderr, flush=True)

    event_risks = ER.batch_check_candidates(cand_for_ev, cut=cut, online=check_online, kdata_dir=kdata_dir)
    event_risk_summary = ER.summarize_event_check(event_risks)

    summary = dict(
        cut=cut,
        prev_cut=prev_cut,
        definition_hash=dhash,
        raw_added=raw_added_today,
        raw_backfilled=raw_backfilled,
        raw_skipped=raw_skipped_today,
        raw_total=len(all_raw_rows),
        exec_added=exec_added_total,
        exec_backfilled=exec_backfilled,
        exec_skipped_dup=exec_skipped_dup,
        exec_skipped_term=exec_skipped_term,
        exec_verify=exec_verify,
        pending_after=len(pending_after),
        forward_added=fwd_res["added"],
        forward_updated_facts=fwd_res["updated_facts"],
        forward_total=fwd_res["total"],
        gap_days=gap_days,
        missed_dates=missed_dates,
        uncovered_missed=uncovered_missed,
        unresolved_uncovered_dates=unresolved_uncovered,
        gap_alert=gap_alert,
        decision_audit=decision_audit,
        replay=replay,
        event_risk_summary=event_risk_summary,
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
    da = s["decision_audit"]
    print(
        f"ledger_sync cut={s['cut']} | raw +{s['raw_added']} (bf {s['raw_backfilled']}, dup {s['raw_skipped']}, tot {s['raw_total']}) | "
        f"exec +{s['exec_added']} (bf {s['exec_backfilled']}, verify {s['exec_verify']}, pending {s['pending_after']}) | "
        f"fwd +{s['forward_added']} (tot {s['forward_total']}, valid_alpha {da['valid_alpha']}, integrity {da['integrity_ok']}) | "
        f"gap={s['gap_days']} | replay({s['prev_cut']}) consistent={rep['consistent']} diffs={len(rep['differences'])}",
        flush=True,
    )
    if s["gap_alert"]:
        print("[ALERT]", s["gap_alert"], flush=True)
    if not da["integrity_ok"]:
        print("[ALERT] 决策账本完整性异常:", da["chain_errors"] + da["untimestamped"] + da["tampered"], flush=True)
    if not rep["consistent"]:
        print("[WARN] 逐日回放发现不一致，详见 ledger_sync.json:", rep["differences"], flush=True)


if __name__ == "__main__":
    main()
