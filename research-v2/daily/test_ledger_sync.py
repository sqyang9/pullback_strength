#!/usr/bin/env python3
"""Integration tests for ledger_sync.py (T+1 executable adjudication, ex-div coord, replay, forward sync)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ledger as L  # noqa: E402
import ledger_sync as LS  # noqa: E402


class TestLedgerSync(unittest.TestCase):
    def _write_bar(self, bars_dir: Path, sym: str, rows: list[dict]):
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df.to_parquet(bars_dir / f"{sym}.parquet", index=False)

    def test_full_two_day_lifecycle_and_idempotency(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_p = root / "raw.csv"
            exec_p = root / "exec.csv"
            fwd_p = root / "fwd.csv"
            subj_p = root / "subj.csv"
            bars = root / "bars"
            bars.mkdir()

            # Day 1 (2026-12-24): 3 new signals (平台, VCP, trough)
            run1 = root / "run1"
            run1.mkdir()
            pd.DataFrame({"date": ["2026-12-23", "2026-12-24"]}).to_csv(run1 / "market.csv", index=False)
            scan1 = {
                "cut": "2026-12-24",
                "platform_sig": [{"sym": "sh600001", "name": "甲", "date": "2026-12-24", "E": 10.50, "P": 10.00}],
                "vcp_sig": [{"sym": "sz300001", "name": "乙", "date": "2026-12-24", "close": 20.00, "stop": 18.50}],
                "trough_sig": [{"sym": "sz000001", "name": "丙", "date": "2026-12-24", "close": 8.00, "stop": 7.00}],
            }
            (run1 / "scan_result.json").write_text(json.dumps(scan1), encoding="utf8")
            (run1 / "report.md").write_text("# Report\n", encoding="utf8")
            (run1 / "report.html").write_text("<html><body><h1>R</h1></body></html>", encoding="utf8")

            s1 = LS.sync_run(run1, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                             forward_path=fwd_p, subj_path=subj_p, kdata_dir=root / "nokdata", check_online=False)
            self.assertEqual(s1["raw_added"], 3)
            self.assertEqual(s1["exec_added"], 0)
            self.assertEqual(s1["pending_after"], 3)
            self.assertTrue(s1["replay"]["consistent"])

            # Day 2 (2026-12-25):
            # - sh600001 opens at 10.60 (> 10.00, normal) -> 可执行 (enters forward_record!)
            # - sz300001 opens at 24.00 one-word 20% limit-up (20 -> 24) -> 未成交
            # - sz000001 has no bar on 2026-12-25 (suspended) -> 等待 (wait_days=1)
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

            run2 = root / "run2"
            run2.mkdir()
            pd.DataFrame({"date": ["2026-12-23", "2026-12-24", "2026-12-25"]}).to_csv(run2 / "market.csv", index=False)
            scan2 = dict(scan1, cut="2026-12-25")  # carries 15d history including 2026-12-24!
            (run2 / "scan_result.json").write_text(json.dumps(scan2), encoding="utf8")
            (run2 / "coverage.json").write_text(json.dumps({"sh600001": "2026-12-25", "sz300001": "2026-12-25", "sz000001": "2026-12-24"}), encoding="utf8")
            (run2 / "report.md").write_text("# Report 2\n", encoding="utf8")
            (run2 / "report.html").write_text("<html><body><h1>R2</h1></body></html>", encoding="utf8")

            s2 = LS.sync_run(run2, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                             forward_path=fwd_p, subj_path=subj_p, kdata_dir=root / "nokdata", check_online=False)
            self.assertEqual(s2["raw_added"], 0)
            self.assertEqual(s2["exec_added"], 3)
            self.assertEqual(s2["pending_after"], 1)  # only suspended sz000001 remains pending
            self.assertEqual(s2["forward_added"], 1)  # only sh600001 (可执行) enters forward_record
            self.assertTrue(s2["replay"]["consistent"])
            self.assertEqual(s2["replay"]["common"], 3)

            exec_rows = {r["sym"]: r["status"] for r in L._read_rows(str(exec_p), L.EXEC_FIELDS)}
            self.assertEqual(exec_rows, {"sh600001": "可执行", "sz300001": "未成交", "sz000001": "等待"})

            # Re-running Day 2 must be 100% idempotent
            s2_dup = LS.sync_run(run2, bars_dir=bars, raw_path=raw_p, exec_path=exec_p,
                                 forward_path=fwd_p, subj_path=subj_p, kdata_dir=root / "nokdata", check_online=False)
            self.assertEqual(s2_dup["exec_added"], 0)
            self.assertEqual(s2_dup["forward_added"], 0)
            self.assertIn(LS.HTML_START, (run2 / "report.html").read_text(encoding="utf8"))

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
