#!/usr/bin/env python3
"""Integration & adversarial tests for ledger_sync.py + record_decision.py.

Covers:
  1. T-day forward_record creation + pre-open/intraday wall-clock timestamping + hash chain;
  2. Post-hoc decision quarantine, mandatory reason tags, anti-overwrite & --amend quarantine;
  3. Tamper detection (untimestamped manual CSV edit, mismatched hash, broken decision_log chain);
  4. Missed-day catch-up: backfilling missed raw signals within 15-day window + EXACT-DATE T+1
     adjudication (never substituting cut date for true T+1 date) + backfill quarantine;
  5. Unrecoverable gap (>15 trading days) critical alert.
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ledger as L  # noqa: E402
import ledger_sync as LS  # noqa: E402

CST = timezone(timedelta(hours=8))


class TestLedgerSync(unittest.TestCase):
    def _write_bar(self, bars_dir: Path, sym: str, rows: list[dict]):
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df.to_parquet(bars_dir / f"{sym}.parquet", index=False)

    def _make_run(self, root: Path, name: str, mkt_dates: list[str], scan_obj: dict,
                  cov_obj: dict | None = None) -> Path:
        rdir = root / name
        rdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"date": mkt_dates}).to_csv(rdir / "market.csv", index=False)
        (rdir / "scan_result.json").write_text(json.dumps(scan_obj), encoding="utf8")
        if cov_obj is not None:
            (rdir / "coverage.json").write_text(json.dumps(cov_obj), encoding="utf8")
        (rdir / "report.md").write_text(f"# Report {name}\n", encoding="utf8")
        (rdir / "report.html").write_text(f"<html><body><h1>{name}</h1></body></html>", encoding="utf8")
        return rdir

    def test_full_two_day_lifecycle_preopen_decision_and_idempotency(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_p = root / "raw.csv"
            exec_p = root / "exec.csv"
            fwd_p = root / "fwd.csv"
            log_p = root / "decision_log.csv"
            runs_p = root / "sync_runs.csv"
            subj_p = root / "subj.csv"
            bars = root / "bars"
            bars.mkdir()

            # Day 1 (2026-12-24): 3 new signals (平台, VCP, trough)
            scan1 = {
                "cut": "2026-12-24",
                "platform_sig": [{"sym": "sh600001", "name": "甲", "date": "2026-12-24", "E": 10.50, "P": 10.00}],
                "vcp_sig": [{"sym": "sz300001", "name": "乙", "date": "2026-12-24", "close": 20.00, "stop": 18.50}],
                "trough_sig": [{"sym": "sz000001", "name": "丙", "date": "2026-12-24", "close": 8.00, "stop": 7.00}],
            }
            run1 = self._make_run(root, "run1", ["2026-12-23", "2026-12-24"], scan1)

            s1 = LS.sync_run(
                run1, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                forward_path=fwd_p, subj_path=subj_p, decision_log_path=log_p, sync_runs_path=runs_p,
                kdata_dir=root / "nokdata", check_online=False,
                now_dt=datetime(2026, 12, 24, 16, 10, tzinfo=CST),
            )
            self.assertEqual(s1["raw_added"], 3)
            self.assertEqual(s1["exec_added"], 0)
            self.assertEqual(s1["pending_after"], 3)
            # CRITICAL: T-day close immediately creates all 3 rows in forward_record so pre-open decisions are possible!
            self.assertEqual(s1["forward_added"], 3)
            self.assertEqual(s1["decision_audit"]["pending_open"], 3)
            self.assertTrue(s1["decision_audit"]["integrity_ok"])

            # Mandatory reason check
            with self.assertRaises(ValueError):
                LS.record_forward_decision(
                    "2026-12-24", "600001", "平台", "买", reason_tag="",
                    now_dt=datetime(2026, 12, 25, 9, 10, tzinfo=CST),
                    forward_path=fwd_p, decision_log_path=log_p, kdata_dir=root / "nokdata",
                )

            # Stamp genuine PRE-OPEN decision on sh600001 at 2026-12-25 09:15
            d1 = LS.record_forward_decision(
                "2026-12-24", "600001", "平台", "买", reason_tag="形态扎实", notes="开盘挂单",
                now_dt=datetime(2026, 12, 25, 9, 15, tzinfo=CST),
                forward_path=fwd_p, decision_log_path=log_p, kdata_dir=root / "nokdata",
            )
            self.assertEqual(d1["decision_timing"], "盘前有效")
            self.assertTrue(d1["is_valid_for_alpha"])

            # Silent overwrite without amend=True MUST be rejected
            with self.assertRaises(ValueError):
                LS.record_forward_decision(
                    "2026-12-24", "600001", "平台", "不买", reason_tag="后悔了",
                    now_dt=datetime(2026, 12, 25, 16, 0, tzinfo=CST),
                    forward_path=fwd_p, decision_log_path=log_p, kdata_dir=root / "nokdata",
                )

            # Stamp INTRADAY decision on sz300001 at 2026-12-25 10:05 -> segregated, MUST NOT count in valid_alpha!
            d2 = LS.record_forward_decision(
                "2026-12-24", "300001", "VCP", "不买", reason_tag="位置偏高",
                now_dt=datetime(2026, 12, 25, 10, 5, tzinfo=CST),
                forward_path=fwd_p, decision_log_path=log_p, kdata_dir=root / "nokdata",
            )
            self.assertEqual(d2["decision_timing"], LS.TIMING_INTRADAY)
            self.assertFalse(d2["is_valid_for_alpha"])

            # Also verify 09:27 (after 09:25 auction open print!) is classified as intraday, NOT pre-open!
            self.assertEqual(
                LS.classify_decision_timing("2026-12-25T09:27:00+08:00", "2026-12-25T09:25:00+08:00", "2026-12-25T15:00:00+08:00"),
                LS.TIMING_INTRADAY,
            )

            # Day 2 (2026-12-25): sh600001 可执行, sz300001 未成交(一字涨停), sz000001 等待(停牌)
            self._write_bar(bars, "sh600001", [
                {"date": "2026-12-24", "open": 10.2, "high": 10.6, "low": 10.1, "close": 10.5, "volume": 1000},
                {"date": "2026-12-25", "open": 10.6, "high": 10.9, "low": 10.4, "close": 10.8, "volume": 1200},
            ])
            self._write_bar(bars, "sz300001", [
                {"date": "2026-12-24", "open": 19.5, "high": 20.1, "low": 19.4, "close": 20.0, "volume": 1000},
                {"date": "2026-12-25", "open": 24.0, "high": 24.0, "low": 24.0, "close": 24.0, "volume": 500},
            ])
            self._write_bar(bars, "sz000001", [
                {"date": "2026-12-24", "open": 7.9, "high": 8.1, "low": 7.8, "close": 8.0, "volume": 1000},
            ])
            run2 = self._make_run(
                root, "run2", ["2026-12-23", "2026-12-24", "2026-12-25"],
                dict(scan1, cut="2026-12-25"),
                {"sh600001": "2026-12-25", "sz300001": "2026-12-25", "sz000001": "2026-12-24"},
            )
            s2 = LS.sync_run(
                run2, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                forward_path=fwd_p, subj_path=subj_p, decision_log_path=log_p, sync_runs_path=runs_p,
                kdata_dir=root / "nokdata", check_online=False,
                now_dt=datetime(2026, 12, 25, 16, 15, tzinfo=CST),
            )
            self.assertEqual(s2["raw_added"], 0)
            self.assertEqual(s2["exec_added"], 3)
            self.assertEqual(s2["pending_after"], 1)
            self.assertEqual(s2["forward_added"], 0)
            self.assertEqual(s2["forward_updated_facts"], 3)
            self.assertEqual(s2["gap_days"], 0)
            self.assertTrue(s2["replay"]["consistent"])
            self.assertEqual(s2["replay"]["common"], 3)
            # ONLY strictly pre-open (<=09:25) decision counts in valid_alpha; intraday is tracked separately!
            self.assertEqual(s2["decision_audit"]["valid_alpha"], 1)
            self.assertEqual(s2["decision_audit"]["intraday_separate"], 1)
            self.assertEqual(s2["decision_audit"]["pending_expired"], 1)  # sz000001 remained undecided after 15:00
            self.assertTrue(s2["decision_audit"]["integrity_ok"])

            fwd_by_code = {r["code"]: r for r in LS._read_csv(fwd_p)}
            self.assertEqual(fwd_by_code["600001"]["exec_status"], "可执行")
            self.assertEqual(fwd_by_code["600001"]["decision"], "买")
            self.assertEqual(fwd_by_code["600001"]["decision_timing"], "盘前有效")
            self.assertEqual(fwd_by_code["600001"]["decision_sha256"], d1["entry_hash"])
            self.assertEqual(fwd_by_code["300001"]["exec_status"], "未成交")

            # Re-running Day 2 must be 100% idempotent
            s2_dup = LS.sync_run(
                run2, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                forward_path=fwd_p, subj_path=subj_p, decision_log_path=log_p, sync_runs_path=runs_p,
                kdata_dir=root / "nokdata", check_online=False,
                now_dt=datetime(2026, 12, 25, 16, 20, tzinfo=CST),
            )
            self.assertEqual(s2_dup["exec_added"], 0)
            self.assertEqual(s2_dup["forward_added"], 0)
            self.assertEqual(s2_dup["forward_updated_facts"], 0)
            self.assertIn(LS.HTML_START, (run2 / "report.html").read_text(encoding="utf8"))

    def test_post_hoc_amend_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_p, exec_p = root / "raw.csv", root / "exec.csv"
            fwd_p, log_p = root / "fwd.csv", root / "decision_log.csv"
            runs_p, subj_p = root / "sync_runs.csv", root / "subj.csv"
            bars = root / "bars"
            bars.mkdir()

            scan1 = {
                "cut": "2026-12-24",
                "platform_sig": [
                    {"sym": "sh600001", "name": "甲", "date": "2026-12-24", "E": 10.50, "P": 10.00},
                    {"sym": "sh600002", "name": "乙", "date": "2026-12-24", "E": 12.00, "P": 11.40},
                ],
                "vcp_sig": [], "trough_sig": [],
            }
            run1 = self._make_run(root, "run1", ["2026-12-24"], scan1)
            LS.sync_run(
                run1, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                forward_path=fwd_p, subj_path=subj_p, decision_log_path=log_p, sync_runs_path=runs_p,
                kdata_dir=root / "nokdata", check_online=False,
                now_dt=datetime(2026, 12, 24, 16, 0, tzinfo=CST),
            )

            # 1. Valid pre-open decision on 600002 at 12-25 09:00, then amended at 12-25 16:00 -> permanently quarantined!
            ok_dec = LS.record_forward_decision(
                "2026-12-24", "600002", "平台", "买", reason_tag="板块强",
                now_dt=datetime(2026, 12, 25, 9, 0, tzinfo=CST),
                forward_path=fwd_p, decision_log_path=log_p, kdata_dir=root / "nokdata",
            )
            self.assertTrue(ok_dec["is_valid_for_alpha"])
            am = LS.record_forward_decision(
                "2026-12-24", "600002", "平台", "不买", reason_tag="改口", amend=True,
                now_dt=datetime(2026, 12, 25, 16, 0, tzinfo=CST),
                forward_path=fwd_p, decision_log_path=log_p, kdata_dir=root / "nokdata",
            )
            self.assertIn("改判", am["decision_timing"])
            self.assertFalse(am["is_valid_for_alpha"])

            # 2. Post-hoc decision AFTER T+1 15:00 (12-26 10:00) -> quarantined from subjective Alpha!
            late = LS.record_forward_decision(
                "2026-12-24", "600001", "平台", "买", reason_tag="事后看着好",
                now_dt=datetime(2026, 12, 26, 10, 0, tzinfo=CST),
                forward_path=fwd_p, decision_log_path=log_p, kdata_dir=root / "nokdata",
            )
            self.assertIn("事后补填", late["decision_timing"])
            self.assertFalse(late["is_valid_for_alpha"])
            aud = LS.audit_forward_decisions(fwd_p, log_p, now_dt=datetime(2026, 12, 26, 11, 0, tzinfo=CST))
            self.assertTrue(aud["integrity_ok"], aud)
            self.assertEqual(aud["valid_alpha"], 0)
            self.assertEqual(aud["quarantined"], 2)

            # 3. Simulate subtle Excel tamper: editing ONLY decision_timing from 事后补填 to 盘前有效!
            rows = LS._read_csv(fwd_p)
            orig_timing = rows[0]["decision_timing"]
            rows[0]["decision_timing"] = "盘前有效"
            LS._atomic_write_csv(fwd_p, LS.FORWARD_FIELDS, rows)
            aud_timing = LS.audit_forward_decisions(fwd_p, log_p, sync_runs_path=runs_p, kdata_dir=root / "nokdata")
            self.assertFalse(aud_timing["integrity_ok"])
            self.assertEqual(aud_timing["valid_alpha"], 0)  # MUST NOT count forged timing as valid_alpha!
            self.assertGreaterEqual(aud_timing["tampered_count"], 1)
            rows[0]["decision_timing"] = orig_timing

            # 3b. Simulate forging decision_deadline_open later than true T+1 09:25 (even in both CSV + log!)
            rows_orig_open = rows[0]["decision_deadline_open"]
            rows[0]["decision_deadline_open"] = "2026-12-25T14:59:00+08:00"
            LS._atomic_write_csv(fwd_p, LS.FORWARD_FIELDS, rows)
            aud_open_forge = LS.audit_forward_decisions(fwd_p, log_p, sync_runs_path=runs_p, kdata_dir=root / "nokdata")
            self.assertFalse(aud_open_forge["integrity_ok"])
            self.assertEqual(aud_open_forge["valid_alpha"], 0)
            rows[0]["decision_deadline_open"] = rows_orig_open

            # 4. Simulate manual Excel tamper on forward_record.csv (changing decision without decision_log!)
            rows[1]["decision"] = "买"
            LS._atomic_write_csv(fwd_p, LS.FORWARD_FIELDS, rows)
            aud_t1 = LS.audit_forward_decisions(fwd_p, log_p, sync_runs_path=runs_p, kdata_dir=root / "nokdata")
            self.assertFalse(aud_t1["integrity_ok"])
            self.assertEqual(aud_t1["tampered_count"], 1)

            # 5. Simulate untimestamped manual edit (clearing decision_at while decision="买")
            rows[1]["decision_at"] = ""
            LS._atomic_write_csv(fwd_p, LS.FORWARD_FIELDS, rows)
            aud_t2 = LS.audit_forward_decisions(fwd_p, log_p, sync_runs_path=runs_p, kdata_dir=root / "nokdata")
            self.assertFalse(aud_t2["integrity_ok"])
            self.assertEqual(aud_t2["untimestamped_count"], 1)

            # 6. Simulate tampering inside append-only decision_log.csv -> chain_valid MUST become False!
            lrows = LS._read_csv(log_p)
            lrows[0]["decision"] = "不买"
            LS._atomic_write_csv(log_p, LS.DECISION_LOG_FIELDS, lrows)
            aud_t3 = LS.audit_forward_decisions(fwd_p, log_p, sync_runs_path=runs_p, kdata_dir=root / "nokdata")
            self.assertFalse(aud_t3["chain_valid"])
            self.assertFalse(aud_t3["integrity_ok"])

    def test_missed_days_backfill_raw_and_exact_t1_adjudication(self):
        """Missing Dec 23 & Dec 24 must backfill Dec 23 raw signal AND judge each signal on its TRUE T+1 date."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_p, exec_p = root / "raw.csv", root / "exec.csv"
            fwd_p, log_p = root / "fwd.csv", root / "decision_log.csv"
            runs_p, subj_p = root / "sync_runs.csv", root / "subj.csv"
            bars = root / "bars"
            bars.mkdir()

            # Day 1 (2026-12-22): Signal A (sh600001, invalid=10.00) runs normally
            scan_d1 = {
                "cut": "2026-12-22",
                "platform_sig": [{"sym": "sh600001", "name": "甲", "date": "2026-12-22", "E": 10.50, "P": 10.00}],
                "vcp_sig": [], "trough_sig": [],
            }
            run_d1 = self._make_run(root, "run_d1", ["2026-12-21", "2026-12-22"], scan_d1)
            LS.sync_run(
                run_d1, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                forward_path=fwd_p, subj_path=subj_p, decision_log_path=log_p, sync_runs_path=runs_p,
                kdata_dir=root / "nokdata", check_online=False,
                now_dt=datetime(2026, 12, 22, 16, 0, tzinfo=CST),
            )

            # USER MISSES 2026-12-23 AND 2026-12-24!
            # Meanwhile:
            # - On 2026-12-23 (Signal A's true T+1): sh600001 opened at 10.60 > 10.00 -> MUST be 可执行 on 2026-12-23!
            #   (Even though on 12-25 it crashed to 9.20 <= 10.00!)
            # - On 2026-12-23: Signal B (sz000002, invalid=20.00) was confirmed!
            # - On 2026-12-24 (Signal B's true T+1): sz000002 opened at 19.50 <= 20.00 -> MUST be 放弃 on 2026-12-24!
            #   (Even though on 12-25 it bounced back to 21.00 > 20.00!)
            self._write_bar(bars, "sh600001", [
                {"date": "2026-12-22", "open": 10.2, "high": 10.6, "low": 10.1, "close": 10.5, "volume": 1000},
                {"date": "2026-12-23", "open": 10.6, "high": 10.8, "low": 10.4, "close": 10.7, "volume": 1000},
                {"date": "2026-12-24", "open": 9.8,  "high": 9.9,  "low": 9.5,  "close": 9.6,  "volume": 1000},
                {"date": "2026-12-25", "open": 9.2,  "high": 9.4,  "low": 9.0,  "close": 9.1,  "volume": 1000},
            ])
            self._write_bar(bars, "sz000002", [
                {"date": "2026-12-23", "open": 20.5, "high": 21.0, "low": 20.4, "close": 20.8, "volume": 1000},
                {"date": "2026-12-24", "open": 19.5, "high": 20.1, "low": 19.2, "close": 19.8, "volume": 1000},
                {"date": "2026-12-25", "open": 21.0, "high": 21.5, "low": 20.8, "close": 21.2, "volume": 1000},
            ])

            scan_d4 = {
                "cut": "2026-12-25",
                "platform_sig": [
                    {"sym": "sh600001", "name": "甲", "date": "2026-12-22", "E": 10.50, "P": 10.00},
                ],
                "vcp_sig": [],
                "trough_sig": [
                    {"sym": "sz000002", "name": "乙", "date": "2026-12-23", "close": 20.80, "stop": 20.00},
                ],
            }
            run_d4 = self._make_run(
                root, "run_d4", ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"], scan_d4
            )
            s4 = LS.sync_run(
                run_d4, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                forward_path=fwd_p, subj_path=subj_p, decision_log_path=log_p, sync_runs_path=runs_p,
                kdata_dir=root / "nokdata", check_online=False,
                now_dt=datetime(2026, 12, 25, 16, 10, tzinfo=CST),
            )
            self.assertEqual(s4["gap_days"], 2)
            self.assertEqual(s4["missed_dates"], ["2026-12-23", "2026-12-24"])
            self.assertIn("漏跑 2 个交易日", s4["gap_alert"])
            self.assertEqual(s4["raw_backfilled"], 1)
            self.assertEqual(s4["exec_backfilled"], 2)
            self.assertEqual(s4["pending_after"], 0)

            exec_by_code = {r["code"]: r for r in L._read_rows(str(exec_p), L.EXEC_FIELDS)}
            # Signal A judged on TRUE T+1 2026-12-23 at 10.60 -> 可执行 (NOT 12-25 9.20!)
            self.assertEqual(exec_by_code["600001"]["check_date"], "2026-12-23")
            self.assertEqual(exec_by_code["600001"]["status"], "可执行")
            self.assertAlmostEqual(float(exec_by_code["600001"]["open_price"]), 10.6, places=3)
            # Signal B judged on TRUE T+1 2026-12-24 at 19.50 -> 放弃 (NOT 12-25 21.00!)
            self.assertEqual(exec_by_code["000002"]["check_date"], "2026-12-24")
            self.assertEqual(exec_by_code["000002"]["status"], "放弃")
            self.assertAlmostEqual(float(exec_by_code["000002"]["open_price"]), 19.5, places=3)

            # Backfilled Signal B must be quarantined with backfill_flag="漏跑补录"
            fwd_by_code = {r["code"]: r for r in LS._read_csv(fwd_p)}
            self.assertEqual(fwd_by_code["000002"]["backfill_flag"], "漏跑补录")

            # Heartbeat ledger must record both backfilled days and today
            run_modes = {r["cut"]: r["mode"] for r in LS._read_csv(runs_p)}
            self.assertEqual(run_modes["2026-12-22"], "normal")
            self.assertEqual(run_modes["2026-12-23"], "backfilled_gap")
            self.assertEqual(run_modes["2026-12-24"], "backfilled_gap")
            self.assertEqual(run_modes["2026-12-25"], "normal_after_gap")

    def test_uncovered_gap_over_15_trading_days_alerts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_p, exec_p = root / "raw.csv", root / "exec.csv"
            fwd_p, log_p = root / "fwd.csv", root / "decision_log.csv"
            runs_p, subj_p = root / "sync_runs.csv", root / "subj.csv"
            bars = root / "bars"
            bars.mkdir()

            dates20 = [str(d.date()) for d in pd.bdate_range("2026-11-25", periods=20)]
            r1 = self._make_run(root, "r1", dates20[:1], {"cut": dates20[0], "platform_sig": [], "vcp_sig": [], "trough_sig": []})
            LS.sync_run(
                r1, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                forward_path=fwd_p, subj_path=subj_p, decision_log_path=log_p, sync_runs_path=runs_p,
                kdata_dir=root / "nokdata", check_online=False,
            )
            # Jump 19 trading days later (18 missed days -> 4 dates exceed the 15-day scan window!)
            r2 = self._make_run(root, "r2", dates20, {"cut": dates20[-1], "platform_sig": [], "vcp_sig": [], "trough_sig": []})
            s2 = LS.sync_run(
                r2, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                forward_path=fwd_p, subj_path=subj_p, decision_log_path=log_p, sync_runs_path=runs_p,
                kdata_dir=root / "nokdata", check_online=False,
            )
            self.assertEqual(s2["gap_days"], 18)
            self.assertEqual(len(s2["uncovered_missed"]), 4)
            self.assertEqual(len(s2["unresolved_uncovered_dates"]), 4)
            self.assertIn("超出近15日扫描窗口", s2["gap_alert"])

            # Next day (normal run!): unresolved >14d gap MUST KEEP ALERTING (never goes silent after Day 1!)
            d_next = str((pd.Timestamp(dates20[-1]) + pd.offsets.BDay(1)).date())
            r3 = self._make_run(root, "r3", dates20 + [d_next], {
                "cut": d_next, "platform_sig": [], "vcp_sig": [], "trough_sig": [],
                "trough_form": [{"sym": "sh600999", "name": "*ST形成中"}],
            })
            s3 = LS.sync_run(
                r3, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                forward_path=fwd_p, subj_path=subj_p, decision_log_path=log_p, sync_runs_path=runs_p,
                kdata_dir=root / "nokdata", check_online=False,
            )
            self.assertEqual(s3["gap_days"], 0)
            self.assertEqual(len(s3["unresolved_uncovered_dates"]), 4)
            self.assertIn("持续未解决历史缺口", s3["gap_alert"])
            # Also verify forming candidates ARE checked by event_risk!
            self.assertTrue(any(e["sym"] == "sh600999" and e["risk_level"] == "高风险" for e in s3["event_risks"]))

    def test_coverage_error_marked_pending_verification(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pending = [{"signal_date": "2026-12-24", "code": "600001", "sym": "sh600001",
                        "name": "甲", "pattern": "平台", "invalid_price": "10.0000", "wait_days": 0}]
            res = LS.evaluate_pending_t1(pending, cut="2026-12-25",
                                         coverage={"sh600001": "error: timeout"}, kdata_dir=root / "no")
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0]["status"], "待核验")


if __name__ == "__main__":
    unittest.main(verbosity=2)
