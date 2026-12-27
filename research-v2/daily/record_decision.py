#!/usr/bin/env python3
"""口径一主观前瞻决策签章工具（强制打系统时钟时间戳 + SHA256 哈希链）。

用途：杜绝“事后看涨跌再填买/不买”污染前瞻主观 Alpha 统计。
  - 每次决策自动记录系统时钟 decision_at，对照 decision_deadline_open (T+1 09:25 集合竞价出价前) 与
    decision_deadline_close (T+1 15:00) 自动分类：
      * 盘前有效（≤ T+1 09:25）：唯一计入主观 Alpha 统计（零开盘价与日内走势前视）
      * 盘中单列（T+1 09:25~15:00）：正常签章入账单列复盘，绝不混入盘前主观 Alpha
      * 事后补填 / 漏跑补录 / 改判：自动隔离，剔除主观 Alpha 统计
  - 同步追加到防篡改哈希链日志 quiz/decision_log.csv，并更新 quiz/forward_record.csv。

常用命令：
  1. 查看当前所有待填决策与截止时间：
     python -X utf8 -B research-v2/daily/record_decision.py --list
  2. 登记一笔决策（买/不买必须填 --reason 理由标签）：
     python -X utf8 -B research-v2/daily/record_decision.py --signal-date 2026-12-25 --code 600001 --pattern 平台 --decision 买 --reason 形态扎实 --notes "低吸"
  3. 审计全部前瞻决策哈希链与时间戳完整性：
     python -X utf8 -B research-v2/daily/record_decision.py --audit
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ledger_sync as LS  # noqa: E402


def cmd_list(forward_path: Path) -> None:
    LS.ensure_optional_ledgers(forward_path=forward_path)
    rows = LS._read_csv(forward_path)
    now = LS._now_cst()
    pending = [r for r in rows if str(r.get("decision", "")).strip() in ("", "待填")]
    if not pending:
        print("当前无待填前瞻决策（forward_record.csv 共 %d 行）。" % len(rows))
        return
    print(f"待填前瞻决策共 {len(pending)} 笔（当前时间 {now.isoformat(timespec='seconds')}）：")
    print("-" * 105)
    print(f"{'信号日':10s} {'代码':6s} {'名称':8s} {'形态':6s} {'确认价':>8s} {'失效位':>8s} {'盘前截止':20s} {'盘中截止':20s} {'窗口状态'}")
    print("-" * 105)
    for r in pending:
        d_open = LS._parse_iso_dt(r.get("decision_deadline_open", ""))
        d_close = LS._parse_iso_dt(r.get("decision_deadline_close", ""))
        if r.get("backfill_flag"):
            st = "漏跑补录(剔除Alpha)"
        elif d_close and now > d_close:
            st = "⚠️ 已过盘中截止(补填将剔除Alpha)"
        elif d_open and now > d_open:
            st = "盘中窗口(09:25~15:00，单列不计主观Alpha)"
        else:
            st = "✅ 盘前有效窗口(≤09:25，计主观Alpha)"
        print(
            f"{r['signal_date']:10s} {r['code']:6s} {r['name'][:8]:8s} {r['pattern']:6s} "
            f"{str(r.get('confirm_price','')):>8s} {str(r.get('invalid_price','')):>8s} "
            f"{str(r.get('decision_deadline_open',''))[:19]:20s} {str(r.get('decision_deadline_close',''))[:19]:20s} {st}"
        )


def cmd_audit(forward_path: Path, decision_log_path: Path) -> int:
    LS.ensure_optional_ledgers(forward_path=forward_path, decision_log_path=decision_log_path)
    res = LS.audit_forward_decisions(forward_path=forward_path, decision_log_path=decision_log_path)
    print(
        f"[decision_audit] total={res['total']} | 有效盘前Alpha={res['valid_alpha']} | "
        f"盘中单列(不计Alpha)={res.get('intraday_separate', 0)} | "
        f"待填未过期={res['pending_open']} | 过期未填={res['pending_expired']} | "
        f"剔除污染={res['quarantined']} | 哈希链完整={res['integrity_ok']}"
    )
    if not res["integrity_ok"]:
        for e in res["chain_errors"] + res["untimestamped"] + res["tampered"]:
            print("[ALERT]", e)
        return 2
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="口径一主观前瞻决策签章工具（防篡改时间戳+哈希链）")
    ap.add_argument("--list", "--list-pending", dest="list_pending", action="store_true", help="列出全部待填决策与截止时间")
    ap.add_argument("--audit", action="store_true", help="审计前瞻决策时间戳与哈希链完整性")
    ap.add_argument("--signal-date", default=None, help="信号确认日 YYYY-MM-DD")
    ap.add_argument("--code", default=None, help="股票代码（6位或 sh/sz 前缀）")
    ap.add_argument("--pattern", default=None, help="形态（平台 / VCP / trough）")
    ap.add_argument("--decision", default=None, choices=["买", "不买", "观察"], help="主观决策")
    ap.add_argument("--reason", default="", help="理由标签（决策为 买/不买 时必填，如 板块共振/形态扎实/位置偏高）")
    ap.add_argument("--notes", default="", help="补充备注（可选）")
    ap.add_argument("--amend", action="store_true", help="显式改判已有决策（将永久标记为改判并剔除主观Alpha）")
    ap.add_argument("--forward-csv", default=str(LS.FORWARD_CSV), help=argparse.SUPPRESS)
    ap.add_argument("--decision-log", default=str(LS.DECISION_LOG_CSV), help=argparse.SUPPRESS)
    args = ap.parse_args()

    fwd_p = Path(args.forward_csv)
    log_p = Path(args.decision_log)

    if args.list_pending:
        cmd_list(fwd_p)
        return
    if args.audit:
        raise SystemExit(cmd_audit(fwd_p, log_p))

    if not (args.signal_date and args.code and args.pattern and args.decision):
        ap.error("登记决策必须同时提供 --signal-date, --code, --pattern, --decision（或使用 --list / --audit）")

    res = LS.record_forward_decision(
        signal_date=args.signal_date,
        code=args.code,
        pattern=args.pattern,
        decision=args.decision,
        reason_tag=args.reason,
        notes=args.notes,
        amend=args.amend,
        forward_path=fwd_p,
        decision_log_path=log_p,
    )
    print(
        f"[已签章落账] {res['key']} -> 决策={res['decision']} | 理由={res['reason_tag']} | "
        f"时间={res['decision_at']} | 时效={res['decision_timing']} | "
        f"计入主观Alpha={res['is_valid_for_alpha']} | hash={res['entry_hash'][:16]} (seq={res['seq']})"
    )


if __name__ == "__main__":
    main()
