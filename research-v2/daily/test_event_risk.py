#!/usr/bin/env python3
"""Unit tests for event_risk.py (offline ST, calendar window, liquidity, and graceful offline fallback)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import event_risk as ER  # noqa: E402


class TestEventRisk(unittest.TestCase):
    def test_st_and_delist_detection(self):
        self.assertIn("ST/*ST风险股", ER.check_st_name("*ST华微"))
        self.assertIn("退市整理风险", ER.check_st_name("退市园城"))
        self.assertEqual(ER.check_st_name("贵州茅台"), [])

    def test_earnings_windows(self):
        self.assertIsNotNone(ER.check_earnings_window("2026-01-25"))
        self.assertIsNotNone(ER.check_earnings_window("2026-04-28"))
        self.assertIsNotNone(ER.check_earnings_window("2026-08-26"))
        self.assertIsNotNone(ER.check_earnings_window("2026-10-29"))
        self.assertIsNone(ER.check_earnings_window("2026-12-25"))

    def test_offline_check_never_crashes(self):
        r = ER.check_stock_events("sh600519", "*ST测试", "2026-04-25", online=False, kdata_dir=Path("nonexistent"))
        self.assertEqual(r["risk_level"], "高风险")
        self.assertTrue(any("ST" in x for x in r["flags"]))
        self.assertTrue(any("年报" in x for x in r["flags"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
