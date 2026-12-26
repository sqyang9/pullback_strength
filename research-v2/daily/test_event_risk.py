#!/usr/bin/env python3
"""Unit tests for event_risk.py (explicit online/partial/offline/capped status exposure)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_offline_check_exposes_offline_status(self):
        r = ER.check_stock_events("sh600519", "*ST测试", "2026-04-25", online=False, kdata_dir=Path("nonexistent"))
        self.assertEqual(r["risk_level"], "高风险")
        self.assertFalse(r["online_checked"])
        self.assertIn("离线模式", r["online_status"])
        s = ER.summarize_event_check([r])
        self.assertTrue(s["degraded"])
        self.assertEqual(s["offline_skipped"], 1)

    def test_partial_and_full_online_failure_explicitly_reported(self):
        with patch.object(ER, "fetch_upcoming_unlocks", return_value=([], True, "")), \
             patch.object(ER, "fetch_recent_risk_notices", return_value=([], False, "TimeoutError")):
            r_part = ER.check_stock_events("sh600001", "甲", "2026-12-25", online=True, kdata_dir=Path("nonexistent"))
        self.assertFalse(r_part["online_checked"])  # strict AND!
        self.assertEqual(r_part["online_status"], "部分在线(公告失败)")
        self.assertTrue(any("公告接口失败" in e for e in r_part["errors"]))

        with patch.object(ER, "fetch_upcoming_unlocks", return_value=([], False, "URLError")), \
             patch.object(ER, "fetch_recent_risk_notices", return_value=([], False, "URLError")):
            r_fail = ER.check_stock_events("sh600002", "乙", "2026-12-25", online=True, kdata_dir=Path("nonexistent"))
        self.assertEqual(r_fail["online_status"], "在线失败(降级离线)")

        s = ER.summarize_event_check([r_part, r_fail])
        self.assertTrue(s["degraded"])
        self.assertEqual(s["partial_online"], 1)
        self.assertEqual(s["online_failed"], 1)

    def test_batch_cap_explicitly_marks_capped_offline(self):
        with patch.object(ER, "fetch_upcoming_unlocks", return_value=([], True, "")), \
             patch.object(ER, "fetch_recent_risk_notices", return_value=([], True, "")):
            res = ER.batch_check_candidates(
                [{"sym": "sh600001", "name": "甲"}, {"sym": "sh600002", "name": "乙"}],
                cut="2026-12-25", online=True, max_online=1, kdata_dir=Path("nonexistent"),
            )
        self.assertEqual(res[0]["online_status"], "全在线(解禁+公告)")
        self.assertTrue(res[0]["online_checked"])
        self.assertEqual(res[1]["online_status"], "超上限降级离线")
        self.assertFalse(res[1]["online_checked"])
        s = ER.summarize_event_check(res)
        self.assertTrue(s["degraded"])
        self.assertEqual(s["capped_skipped"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
