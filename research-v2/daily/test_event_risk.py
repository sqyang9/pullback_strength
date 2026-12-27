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

    def test_notice_keyword_negations_and_blowup_detection(self):
        # Classic A-share false positives MUST NOT trigger!
        for benign in [
            "关于控股股东承诺不减持公司股份的公告",
            "关于控股股东承诺未来6个月内不通过二级市场减持公司股份的公告",
            "关于提前终止减持计划的公告",
            "关于股东提前终止本次减持计划的公告",
            "关于特定股东未实施减持计划的公告",
            "2026年度业绩预告：预计净利润同比预增120%",
            "2026年度业绩预告：预计净利润实现扭亏为盈（上年同期亏损）",
            "关于申请撤销退市风险警示的公告",
            "关于撤销对公司股票实施退市风险警示的公告",
            "关于部分限售股暂不解禁的提示性公告",
            "关于不向下修正“金05转债”转股价格的公告",
            "关于“金05转债”预计触发转股价格向下修正的提示性公告",
            "关于控股股东部分股份解除司法冻结的公告",
            "关于部分银行账户解除冻结的公告",
            "关于收到中国证监会不予立案通知书的公告",
        ]:
            self.assertEqual(ER.classify_notice_title(benign), [], f"False positive on: {benign}")

        # Real blowup risks & classic real-world phrasings MUST be caught!
        self.assertIn("高管留置/涉案", ER.classify_notice_title("关于公司董事长被留置的公告"))
        self.assertIn("股权/账户冻结", ER.classify_notice_title("关于部分银行账户被司法冻结的公告"))
        self.assertIn("股权/账户冻结", ER.classify_notice_title("关于控股股东部分股份解除冻结及新增司法冻结的公告"))
        self.assertIn("询价转让(变相减持)", ER.classify_notice_title("股东询价转让定价情况提示性公告"))
        self.assertIn("业绩预减/下修", ER.classify_notice_title("2026年度业绩预告修正及业绩下修公告"))
        self.assertIn("业绩预减/下修", ER.classify_notice_title("关于2026年度业绩预告修正公告"))
        self.assertIn("业绩预告(核实盈亏)", ER.classify_notice_title("2026年半年度业绩预告"))
        self.assertIn("异常停牌核查", ER.classify_notice_title("股票交易严重异常波动暨停牌核查公告"))
        self.assertIn("减持公告", ER.classify_notice_title("关于持股5%以上股东拟减持股份的预披露公告"))
        self.assertIn("减持公告", ER.classify_notice_title("关于拟减持股份及承诺未来不减持剩余股份的公告"))
        self.assertIn("解禁公告", ER.classify_notice_title("关于首次公开发行前已发行股份上市流通的提示性公告"))
        self.assertIn("解禁公告", ER.classify_notice_title("关于公司股票解除限售并上市流通的提示性公告"))
        self.assertIn("退市/*ST风险", ER.classify_notice_title("关于公司股票可能被终止上市的风险提示公告"))
        self.assertIn("退市/*ST风险", ER.classify_notice_title("关于公司股票撤销退市风险警示并继续实施其他风险警示的公告"))
        self.assertIn("债务违约/破产重整", ER.classify_notice_title("关于参股公司被申请破产的提示性公告"))
        self.assertIn("债务违约/破产重整", ER.classify_notice_title("关于控股股东股权质押违约风险提示性公告"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
