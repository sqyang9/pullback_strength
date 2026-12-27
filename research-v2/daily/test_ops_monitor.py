#!/usr/bin/env python3
"""Unit tests for ops_monitor.py (QFQ drift detection & missing-report alert)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ops_monitor as OM  # noqa: E402


class TestOpsMonitor(unittest.TestCase):
    def _write_qfq(self, qfq_dir: Path, sym: str, rows: list[dict]):
        qfq_dir.mkdir(parents=True, exist_ok=True)
        (qfq_dir / f"{sym}.json").write_text(json.dumps({"cut": "2026-12-25", "rows": rows}), encoding="utf8")

    def test_new_exdiv_is_not_false_drift_but_historical_rewrite_alerts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            qfq = root / "qfq"
            snaps = root / "snaps"

            # Day 1 snapshot: 2 stocks
            self._write_qfq(qfq, "sh600000", [
                {"d": "2025-07-01", "f": "1.0000"},
                {"d": "2024-07-01", "f": "1.1000"},
                {"d": "2023-07-01", "f": "1.2100"},
            ])
            self._write_qfq(qfq, "sz000001", [
                {"d": "2025-06-01", "f": "1.0000"},
                {"d": "2024-06-01", "f": "1.0500"},
                {"d": "2023-06-01", "f": "1.1025"},
            ])
            d1 = OM.run_qfq_drift_monitor("2026-12-24", qfq_dir=qfq, snap_dir=snaps)
            self.assertEqual(d1["historical_drift_count"], 0)

            # Day 2:
            # - sh600000 has a LEGITIMATE new ex-div on 2026-12-25 (all old factors multiplied by 1.08) -> NOT drift!
            # - sz000001 silently REWRITES 2024-06-01 factor from 1.0500 to 1.0900 -> MUST flag historical drift!
            self._write_qfq(qfq, "sh600000", [
                {"d": "2026-12-25", "f": "1.0000"},
                {"d": "2025-07-01", "f": "1.0800"},
                {"d": "2024-07-01", "f": "1.1880"},  # 1.10 * 1.08
                {"d": "2023-07-01", "f": "1.3068"},  # 1.21 * 1.08
            ])
            self._write_qfq(qfq, "sz000001", [
                {"d": "2025-06-01", "f": "1.0000"},
                {"d": "2024-06-01", "f": "1.0900"},  # rewritten!
                {"d": "2023-06-01", "f": "1.1025"},
            ])
            d2 = OM.run_qfq_drift_monitor("2026-12-25", qfq_dir=qfq, snap_dir=snaps)
            self.assertEqual(d2["new_exdiv_count"], 1)
            self.assertEqual(d2["new_exdiv_samples"][0]["sym"], "sh600000")
            self.assertEqual(d2["historical_drift_count"], 1)
            self.assertEqual(d2["historical_drifts"][0]["sym"], "sz000001")

    def test_qfq_back_insert_single_row_rewrite_wipe_and_mass_loss_caught(self):
        """Close all previously missed QFQ blind spots: back-insert, n=1 rewrite, wiped rows, cache drop."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            qfq, snaps = root / "qfq", root / "snaps"

            # Day 1: 10 symbols (3 special edge cases + 7 normal)
            self._write_qfq(qfq, "sh600001", [{"d": "2025-06-01", "f": "1.0000"}, {"d": "2024-06-01", "f": "1.1000"}])
            self._write_qfq(qfq, "sh600002", [{"d": "2025-06-01", "f": "1.0000"}])  # single-row stock!
            self._write_qfq(qfq, "sh600003", [{"d": "2025-06-01", "f": "1.0000"}, {"d": "2024-06-01", "f": "1.2000"}])
            for i in range(4, 11):
                self._write_qfq(qfq, f"sh6000{i:02d}", [{"d": "2025-06-01", "f": "1.0000"}])
            OM.run_qfq_drift_monitor("2026-12-24", qfq_dir=qfq, snap_dir=snaps)

            # Day 2:
            # 1) sh600001 BACK-INSERTS an older 2022-06-01 split!
            self._write_qfq(qfq, "sh600001", [
                {"d": "2025-06-01", "f": "1.0000"}, {"d": "2024-06-01", "f": "1.1000"}, {"d": "2022-06-01", "f": "1.5000"},
            ])
            # 2) sh600002 (n=1) rewrites its sole row's factor from 1.0000 -> 1.2500!
            self._write_qfq(qfq, "sh600002", [{"d": "2025-06-01", "f": "1.2500"}])
            # 3) sh600003 factor history wiped to empty []!
            self._write_qfq(qfq, "sh600003", [])
            # 4) Delete 6 normal symbols (>50% missing!)
            for i in range(5, 11):
                (qfq / f"sh6000{i:02d}.json").unlink()

            d2 = OM.run_qfq_drift_monitor("2026-12-25", qfq_dir=qfq, snap_dir=snaps)
            drift_syms = {x["sym"] for x in d2["historical_drifts"]}
            self.assertEqual(drift_syms, {"sh600001", "sh600002", "sh600003"})
            self.assertEqual(d2["missing_symbols"], 6)

    def test_k2_acceptance_gate_fail_and_corrupt_json_trigger_ops_alert(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs, qfq, snaps, k2, logs = root / "runs", root / "qfq", root / "snaps", root / "k2", root / "logs"
            rdir = runs / "2026-12-25_20261225_160000"
            rdir.mkdir(parents=True)
            qfq.mkdir()
            (rdir / "report.html").write_text("<html>" + "x" * 1200 + "data:image/png PSF_V2_HTML_START LEDGER_AUDIT_HTML_START</html>", encoding="utf8")
            (rdir / "ledger_sync.json").write_text(json.dumps({"replay": {"consistent": True}}), encoding="utf8")
            (k2 / "reports").mkdir(parents=True)
            (k2 / "ledger").mkdir(parents=True)
            (k2 / "reports" / "k2_order_2026-12-25.html").write_text("<html>" + "y" * 600 + "</html>", encoding="utf8")
            (k2 / "ledger" / "k2_daily_signals.csv").write_text("signal_date,w_core\n2026-12-25,0.333\n", encoding="utf8")
            # Gate FAIL_DEMOTE_TO_SHADOW -> must alert!
            (k2 / "reports" / "k2_order_2026-12-25.json").write_text(json.dumps({
                "acceptance_gate": {"status": "FAIL_DEMOTE_TO_SHADOW", "verdict_text": "降级为影子观察"}
            }), encoding="utf8")
            r1 = OM.run_monitor("2026-12-25", runs_dir=runs, qfq_dir=qfq, snap_dir=snaps, k2_dir=k2, logs_dir=logs)
            self.assertFalse(r1["healthy"])
            self.assertTrue(any("验收门降级" in a for a in r1["alerts"]))

            # Corrupt JSON -> must NOT silently pass!
            (k2 / "reports" / "k2_order_2026-12-25.json").write_text("{corrupt", encoding="utf8")
            r2 = OM.run_monitor("2026-12-25", runs_dir=runs, qfq_dir=qfq, snap_dir=snaps, k2_dir=k2, logs_dir=logs)
            self.assertFalse(r2["healthy"])
            self.assertTrue(any("JSON 解析失败" in a for a in r2["alerts"]))

            # K2 QFQ alert containing word "持仓" MUST NOT be swallowed, and ledger_chain failure MUST alert!
            (k2 / "reports" / "k2_order_2026-12-25.json").write_text(json.dumps({
                "alerts": ["在途持仓 sh600001(甲) 复权警告: QFQ加载异常"],
                "sector_warnings": [],
                "ledger_chain": {"ok": False, "errors": ["k2_paper_nav.csv 第2行哈希链断裂"]},
                "acceptance_gate": {"status": "ACCUMULATING"},
            }), encoding="utf8")
            r3 = OM.run_monitor("2026-12-25", runs_dir=runs, qfq_dir=qfq, snap_dir=snaps, k2_dir=k2, logs_dir=logs)
            self.assertFalse(r3["healthy"])
            self.assertFalse(r3["reports"]["caliber2"]["ok"])
            self.assertTrue(any("复权警告" in a for a in r3["alerts"]))
            self.assertTrue(any("账本哈希链异常" in a for a in r3["alerts"]))

            # Missing PSF_V2_HTML_START or LEDGER_AUDIT_HTML_START MUST alert & NEVER claim healthy=True!
            (k2 / "reports" / "k2_order_2026-12-25.json").write_text(json.dumps({
                "alerts": [], "sector_warnings": [], "ledger_chain": {"ok": True, "errors": []},
                "acceptance_gate": {"status": "ACCUMULATING"},
            }), encoding="utf8")
            (rdir / "report.html").write_text("<html>" + "x" * 1200 + "data:image/png</html>", encoding="utf8")
            r4 = OM.run_monitor("2026-12-25", runs_dir=runs, qfq_dir=qfq, snap_dir=snaps, k2_dir=k2, logs_dir=logs)
            self.assertFalse(r4["healthy"])
            self.assertFalse(r4["reports"]["caliber1"]["ok"])
            self.assertTrue(any("PSF_V2_HTML_START" in a for a in r4["alerts"]))
            self.assertTrue(any("LEDGER_AUDIT_HTML_START" in a for a in r4["alerts"]))

    def test_missing_report_creates_and_clears_alert_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = root / "runs"
            qfq = root / "qfq"
            snaps = root / "snaps"
            k2 = root / "k2"
            logs = root / "logs"
            runs.mkdir()
            qfq.mkdir()

            # Missing both reports -> unhealthy + ALERT file created
            r1 = OM.run_monitor("2026-12-25", runs_dir=runs, qfq_dir=qfq, snap_dir=snaps, k2_dir=k2, logs_dir=logs)
            self.assertFalse(r1["healthy"])
            self.assertTrue((logs / "ALERT_MISSING_REPORT_2026-12-25.txt").is_file())

            # Now create valid Caliber 1 + Caliber 2 outputs -> healthy + ALERT file cleared!
            rdir = runs / "2026-12-25_20261225_160000"
            rdir.mkdir(parents=True)
            (rdir / "report.html").write_text(
                "<html><body>" + ("x" * 1200) + "data:image/png PSF_V2_HTML_START LEDGER_AUDIT_HTML_START</body></html>",
                encoding="utf8",
            )
            (rdir / "ledger_sync.json").write_text(json.dumps({"replay": {"consistent": True}}), encoding="utf8")
            (k2 / "reports").mkdir(parents=True)
            (k2 / "ledger").mkdir(parents=True)
            (k2 / "reports" / "k2_order_2026-12-25.html").write_text("<html>" + ("y" * 600) + "</html>", encoding="utf8")
            (k2 / "ledger" / "k2_daily_signals.csv").write_text("signal_date,w_core\n2026-12-25,0.333\n", encoding="utf8")

            r2 = OM.run_monitor("2026-12-25", runs_dir=runs, qfq_dir=qfq, snap_dir=snaps, k2_dir=k2, logs_dir=logs)
            self.assertTrue(r2["healthy"], r2["alerts"])
            self.assertFalse((logs / "ALERT_MISSING_REPORT_2026-12-25.txt").is_file())

            # Now simulate a K2 paper_nav missed-day gap alert -> ops_monitor MUST flag unhealthy!
            (k2 / "ledger" / "k2_paper_nav.csv").write_text(
                "date,gap_days,gap_alert\n2026-12-25,2,漏跑缺口补结\n", encoding="utf-8-sig"
            )
            r3 = OM.run_monitor("2026-12-25", runs_dir=runs, qfq_dir=qfq, snap_dir=snaps, k2_dir=k2, logs_dir=logs)
            self.assertFalse(r3["healthy"])
            self.assertTrue(any("漏跑缺口" in a for a in r3["alerts"]))
            self.assertTrue((logs / "ALERT_MISSING_REPORT_2026-12-25.txt").is_file())

            # Clear K2 gap, simulate Caliber 1 missed-day gap + decision tampering -> ops_monitor MUST alert both!
            (k2 / "ledger" / "k2_paper_nav.csv").write_text("date,gap_days,gap_alert\n2026-12-25,0,\n", encoding="utf-8-sig")
            (rdir / "ledger_sync.json").write_text(json.dumps({
                "replay": {"consistent": True},
                "gap_days": 1,
                "gap_alert": "漏跑 1 个交易日(2026-12-24)",
                "decision_audit": {"integrity_ok": False, "tampered": ["600001 哈希不匹配"]},
            }), encoding="utf8")
            r4 = OM.run_monitor("2026-12-25", runs_dir=runs, qfq_dir=qfq, snap_dir=snaps, k2_dir=k2, logs_dir=logs)
            self.assertFalse(r4["healthy"])
            self.assertTrue(any("口径一前瞻账漏跑缺口" in a for a in r4["alerts"]))
            self.assertTrue(any("口径一前瞻决策账完整性异常" in a for a in r4["alerts"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
