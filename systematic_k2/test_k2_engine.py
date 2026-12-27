#!/usr/bin/env python3
"""Unit & Anti-Lookahead Verification Suite for systematic_k2 (口径二双引擎)."""
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import k2_engine as K2  # noqa: E402


class TestK2Engine(unittest.TestCase):
    def _sample_market(self, n: int = 80) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2025-01-02", periods=n)
        ret = rng.normal(0.001, 0.015, size=n)
        idx = 1000.0 * np.cumprod(1.0 + ret)
        b = np.clip(0.45 + np.cumsum(rng.normal(0.0, 0.04, size=n)), 0.05, 0.95)
        return pd.DataFrame({"date": dates, "ret": ret, "breadth60": b, "idx": idx})

    def test_zero_lookahead_invariance(self):
        """Appending arbitrary future bars must NEVER alter historical signals (incl. Shadow-Deadband)."""
        df_full = self._sample_market(100)
        res_full = K2.compute_macro_signals(df_full)
        for cut_idx in [30, 50, 75]:
            df_trunc = df_full.iloc[:cut_idx].copy()
            res_trunc = K2.compute_macro_signals(df_trunc)
            for col in ["b_ma5", "b_ma10", "b_ma20", "r20", "s5", "s10", "s20", "w_core", "w_core_db", "w_nonc"]:
                a = res_full[col].iloc[:cut_idx].values
                b = res_trunc[col].values
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)

    def test_hysteresis_min_hold_and_override(self):
        b = np.array([0.40, 0.45, 0.42, 0.35, 0.85, 0.70])
        ma = np.array([0.40, 0.40, 0.44, 0.40, 0.88, 0.80])
        st = K2.hysteresis_ma_state(b, ma, hi_thr=0.80, band=0.01, min_hold=2)
        np.testing.assert_array_equal(st, np.array([0., 1., 1., 0., 1., 1.]))

    def test_deadband_skips_single_step_and_triggers_large_jump(self):
        w = np.array([0.0, 1/3, 2/3, 1.0, 2/3, 1/3, 0.0, 1.0])
        # Start 0 -> 1/3 (skip, |dw|=0.33<0.5) -> 2/3 (jump to 2/3!) -> 1.0 (skip, 0.33<0.5)
        # -> 2/3 (stay 2/3) -> 1/3 (skip, 0.33<0.5) -> 0.0 (jump to 0.0!) -> 1.0 (jump to 1.0!)
        db = K2.apply_deadband_series(w, threshold=0.50)
        np.testing.assert_allclose(db, np.array([0.0, 0.0, 2/3, 2/3, 2/3, 2/3, 0.0, 1.0]), atol=1e-9)

    def test_etf_lot_sizing_and_delta_vs_prev_weight(self):
        orders = K2.compute_etf_orders(150_000.0, 2.0 / 3.0, {"sh510500": 6.0, "sh512100": 2.5}, prev_w=1.0 / 3.0)
        self.assertEqual(orders[0]["target_shares"], 8300)
        self.assertEqual(orders[0]["est_prev_shares"], 4100)
        self.assertEqual(orders[0]["est_delta_shares"], 4200)
        self.assertEqual(orders[0]["rebal_action"], "加仓")
        self.assertEqual(orders[1]["target_shares"], 20000)
        self.assertEqual(orders[1]["est_prev_shares"], 10000)
        self.assertEqual(orders[1]["est_delta_shares"], 10000)

    def test_stock_sector_dedup_auto_corrects_manual_csv_typo(self):
        """Even if manual CSV mistypes an open position's sector, authoritative sector_map enforces dedup."""
        scan_res = {
            "platform_sig": [
                {"sym": "sh600001", "name": "股票A", "date": "2026-12-25", "close": 10.0, "P": 9.5},
                {"sym": "sh600002", "name": "股票B", "date": "2026-12-25", "close": 20.0, "P": 19.0},
                {"sym": "sz000001", "name": "股票C", "date": "2026-12-25", "close": 15.0, "P": 14.2},
            ],
            "vcp_sig": [],
            "trough_sig": [],
        }
        sec_map = {
            "sh600001": ("BK001", "半导体"),
            "sh600002": ("BK001", "半导体"),
            "sz000001": ("BK002", "银行"),
            "sz000002": ("BK002", "银行"),
        }
        # Deliberately pass a WRONG manual sector 'BK999' for sz000002!
        open_pos = [{"sym": "000002", "name": "万科A", "sector": "BK999", "sector_name": "手写错误",
                     "buy_date": "2026-12-20", "entry_price": "10.0", "stop_price": "9.0"}]
        validated, warns = K2.validate_and_enrich_positions(open_pos, sec_map)
        self.assertEqual(validated[0]["sym"], "sz000002")
        self.assertEqual(validated[0]["sector"], "BK002")
        self.assertTrue(any("自动纠偏" in w for w in warns))

        res = K2.extract_stock_candidates_for_cut(
            scan_res, "2026-12-25", sec_map, open_pos, stock_sleeve_capital=150_000.0, cap=5, max_per_sector=1
        )
        by_sym = {r["sym"]: r for r in res}
        self.assertEqual(by_sym["sh600001"]["action"], "可开仓")
        self.assertEqual(by_sym["sh600002"]["action"], "跳过")
        self.assertIn("行业去重", by_sym["sh600002"]["reason"])
        # sz000001 MUST still be blocked by sz000002's authoritative sector BK002 despite CSV typo!
        self.assertEqual(by_sym["sz000001"]["action"], "跳过")
        self.assertIn("行业去重", by_sym["sz000001"]["reason"])

        # UNKNOWN sector candidate MUST fail-closed as 待核验 (never bypass max_per_sector=1!)
        scan_unk = {
            "platform_sig": [{"sym": "sh609999", "name": "新股无行业", "date": "2026-12-25", "close": 10.0, "P": 9.5}],
            "vcp_sig": [], "trough_sig": [],
        }
        res_unk = K2.extract_stock_candidates_for_cut(scan_unk, "2026-12-25", sec_map, [], 150_000.0)
        self.assertEqual(res_unk[0]["action"], "待核验")
        self.assertIn("UNKNOWN", res_unk[0]["reason"])

    def test_evaluate_open_stock_exits_stop_trailing_expiry_and_exdiv(self):
        dates_long = pd.bdate_range("2026-09-01", periods=65)
        cut = str(dates_long[-1].date())
        d_buy_short = str(dates_long[-5].date())
        d_buy_old = str(dates_long[0].date())  # 64 trading days before cut -> >=60 expiry!

        def mock_loader(sym: str, _cut: str):
            if sym == "sh600010":
                # Touches initial stop 9.50 intraday on cut
                df = pd.DataFrame({
                    "date": dates_long[-5:], "open": [10.0, 10.2, 10.1, 9.8, 9.7],
                    "high": [10.3, 10.4, 10.2, 9.9, 9.8], "low": [9.9, 10.0, 9.8, 9.6, 9.45],
                    "close": [10.1, 10.2, 9.9, 9.7, 9.6], "prev_close": [10.0, 10.1, 10.2, 9.9, 9.7],
                })
                return df, {}
            if sym == "sh600020":
                # Rallies to highest_close=20.0 -> trail_line=17.0 > stop=10.0; drops to low=16.8 on cut
                df = pd.DataFrame({
                    "date": dates_long[-5:], "open": [11.0, 15.0, 19.0, 18.5, 17.5],
                    "high": [12.0, 16.0, 20.5, 19.0, 17.8], "low": [10.8, 14.8, 18.5, 17.2, 16.8],
                    "close": [11.5, 15.5, 20.0, 17.6, 17.1], "prev_close": [11.0, 11.5, 15.5, 20.0, 17.6],
                })
                return df, {}
            if sym == "sh600030":
                # Held 64 trading days, safely above stop -> must trigger 60-day expiry!
                df = pd.DataFrame({
                    "date": dates_long, "open": 10.5, "high": 10.8, "low": 10.2,
                    "close": 10.6, "prev_close": 10.5,
                })
                return df, {}
            if sym == "sh600040":
                # Ex-dividend 2-for-1 split after buy_date (fmap[buy_date] = 0.5):
                # bought at 20.0, stop 18.0 -> after split adjusted to entry=10.0, stop=9.0; cur_close=10.5 -> HOLD!
                df = pd.DataFrame({
                    "date": dates_long[-5:], "open": [10.0, 10.2, 10.3, 10.4, 10.5],
                    "high": [10.2, 10.4, 10.5, 10.6, 10.7], "low": [9.9, 10.1, 10.2, 10.3, 10.4],
                    "close": [10.1, 10.3, 10.4, 10.5, 10.6], "prev_close": [10.0, 10.1, 10.3, 10.4, 10.5],
                })
                return df, {d_buy_short: 0.5}
            return None, {}

        positions = [
            dict(sym="sh600010", name="止损股", form="平台", sector="B1", sector_name="电子",
                 buy_date=d_buy_short, entry_price="10.0", stop_price="9.5", shares="1000", highest_close="10.2"),
            dict(sym="sh600020", name="移动止盈股", form="VCP", sector="B2", sector_name="医药",
                 buy_date=d_buy_short, entry_price="11.0", stop_price="10.0", shares="500", highest_close=""),
            dict(sym="sh600030", name="到期股", form="trough", sector="B3", sector_name="化工",
                 buy_date=d_buy_old, entry_price="10.0", stop_price="8.5", shares="800", highest_close="10.6"),
            dict(sym="sh600040", name="除权股", form="平台", sector="B4", sector_name="机械",
                 buy_date=d_buy_short, entry_price="20.0", stop_price="18.0", shares="400", highest_close="20.0"),
        ]
        exits = K2.evaluate_open_stock_exits(positions, cut, price_loader=mock_loader)
        by_sym = {e["sym"]: e for e in exits}
        self.assertEqual(by_sym["sh600010"]["exit_action"], "明日开盘卖出")
        self.assertIn("初始止损", by_sym["sh600010"]["exit_reason"])
        self.assertEqual(by_sym["sh600020"]["exit_action"], "明日开盘卖出")
        self.assertIn("15%移动保护线", by_sym["sh600020"]["exit_reason"])
        self.assertAlmostEqual(by_sym["sh600020"]["protect_line"], 17.0, places=3)
        self.assertEqual(by_sym["sh600030"]["exit_action"], "明日开盘卖出")
        self.assertIn("满60交易日到期", by_sym["sh600030"]["exit_reason"])
        self.assertEqual(by_sym["sh600040"]["exit_action"], "继续持有")
        self.assertTrue(by_sym["sh600040"]["exdiv_adjusted"])

        # QFQ failure MUST block automated hold into 待核验!
        def qfq_fail_loader(_sym: str, _cut: str):
            df = pd.DataFrame({
                "date": dates_long[-5:], "open": 10.5, "high": 10.8, "low": 10.2,
                "close": 10.6, "prev_close": 10.5,
            })
            return df, {}, "QFQ加载异常(JSONDecodeError)"

        ex_fail = K2.evaluate_open_stock_exits([positions[0]], cut, price_loader=qfq_fail_loader)
        self.assertEqual(ex_fail[0]["exit_action"], "待核验")
        self.assertIn("阻断自动持仓判定", ex_fail[0]["exit_reason"])

    def test_ledger_idempotency_and_paper_nav_settlement(self):
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "signals.csv"
            np_ = Path(td) / "nav.csv"
            bars_d1 = {
                "sh510500": dict(symbol="sh510500", date="2026-12-24", open=6.0, close=6.0, prev_close=6.0),
                "sh512100": dict(symbol="sh512100", date="2026-12-24", open=2.0, close=2.0, prev_close=2.0),
                "sh510300": dict(symbol="sh510300", date="2026-12-24", open=4.0, close=4.0, prev_close=4.0),
            }
            self.assertEqual(K2.settle_paper_nav(sp, np_, "2026-12-24", bars_d1, "h1"), "initialized_day0")
            self.assertEqual(K2.append_signal_ledger(sp, {"signal_date": "2026-12-24", "w_core": 1/3, "w_core_db": 0.0, "w_nonc": 0.0}), "appended")
            self.assertEqual(K2.append_signal_ledger(sp, {"signal_date": "2026-12-24", "w_core": 0.0, "w_nonc": 0.0}), "exists_skipped")
            with self.assertRaises(ValueError):
                K2.append_signal_ledger(sp, {"signal_date": "2026-12-23", "w_core": 0.0, "w_nonc": 0.0})

            # Day 2: +3% intraday rally. v1.0 steps 0 -> 1/3, while Shadow-Deadband (|dw|=0.33 < 0.5) stays at 0!
            bars_d2 = {
                "sh510500": dict(symbol="sh510500", date="2026-12-25", open=6.0, close=6.18, prev_close=6.0),
                "sh512100": dict(symbol="sh512100", date="2026-12-25", open=2.0, close=2.06, prev_close=2.0),
                "sh510300": dict(symbol="sh510300", date="2026-12-25", open=4.0, close=4.00, prev_close=4.0),
            }
            self.assertEqual(K2.settle_paper_nav(sp, np_, "2026-12-25", bars_d2, "h1", fee_rt=0.001), "settled")
            rows = K2.load_csv_rows(np_)
            self.assertEqual(len(rows), 2)
            # v1.0: (1 - (1/3)*0.0005) * (1 + (1/3)*0.03)
            expected_core = (1.0 - (1/3) * 0.0005) * (1.0 + (1/3) * 0.03)
            self.assertAlmostEqual(float(rows[-1]["nav_core_etf"]), expected_core, places=5)
            # Shadow-Deadband skipped 1/3 step -> stayed 0.0 -> nav=1.0000
            self.assertAlmostEqual(float(rows[-1]["w_db_exec"]), 0.0, places=4)
            self.assertAlmostEqual(float(rows[-1]["nav_core_db"]), 1.0, places=5)
            self.assertEqual(K2.inspect_nav_gaps(rows), [])

    def test_paper_nav_gap_detection_and_multiday_catchup(self):
        """Missing intermediate trading days must NEVER swallow returns and MUST emit gap alerts."""
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "signals.csv"
            np_ = Path(td) / "nav.csv"
            # Full 4-day ETF history: Dec 24 (Day 0), Dec 25 (missed run!), Dec 26 (missed run!), Dec 29 (today)
            hist_500 = pd.DataFrame([
                dict(date_str="2026-12-24", open=10.0, close=10.0, prev_close=10.0),
                dict(date_str="2026-12-25", open=10.0, close=10.5, prev_close=10.0),   # +5% intraday
                dict(date_str="2026-12-26", open=10.5, close=11.025, prev_close=10.5), # +5% intraday
                dict(date_str="2026-12-29", open=11.025, close=11.025, prev_close=11.025), # flat
            ])
            hists = {"sh510500": hist_500, "sh512100": hist_500.copy(), "sh510300": hist_500.copy()}

            self.assertEqual(K2.settle_paper_nav(sp, np_, "2026-12-24", {}, "h1", etf_histories=hists), "initialized_day0")
            # Signal recorded on Dec 24: w_core = 1.0 (full entry on Dec 25 open!). Dec 25 & Dec 26 NOT run!
            K2.append_signal_ledger(sp, {"signal_date": "2026-12-24", "w_core": 1.0, "w_core_db": 1.0, "w_nonc": 0.0})

            st = K2.settle_paper_nav(sp, np_, "2026-12-29", {}, "h1", fee_rt=0.001, etf_histories=hists)
            self.assertEqual(st, "settled_with_gap(2)")
            rows = K2.load_csv_rows(np_)
            # Must have ALL 4 trading days (Dec 24, 25, 26, 29), zero swallowed days!
            self.assertEqual([r["date"] for r in rows], ["2026-12-24", "2026-12-25", "2026-12-26", "2026-12-29"])
            # Dec 25 entered at 1.0 (-0.05% fee) and gained +5%; Dec 26 held 1.0 (missing Dec 25 signal) and gained +5%!
            expected_nav = (1.0 - 0.0005) * 1.05 * 1.05
            self.assertAlmostEqual(float(rows[-1]["nav_core_etf"]), expected_nav, places=5)
            # Buy&Hold benchmark must also reflect full +10.25% compound return, NOT 0%!
            self.assertAlmostEqual(float(rows[-1]["nav_bh_510500"]), 1.1025, places=4)
            gaps = K2.inspect_nav_gaps(rows)
            self.assertGreaterEqual(len(gaps), 2)
            self.assertTrue(any("漏跑缺口补结" in g["gap_alert"] for g in gaps))

    def test_legacy_csv_schema_migration_preserves_existing_rows(self):
        with tempfile.TemporaryDirectory() as td:
            np_ = Path(td) / "k2_paper_nav.csv"
            old_cols = [
                "date", "prev_date", "w_core_exec", "w_nonc_exec",
                "ret_510500", "ret_512100", "ret_510300",
                "nav_core_etf", "nav_nonc_etf",
                "nav_bh_510300", "nav_bh_510500", "nav_bh_512100",
                "turn_core", "turn_nonc", "engine_hash",
            ]
            with np_.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=old_cols)
                w.writeheader()
                w.writerow({
                    "date": "2026-12-25", "prev_date": "", "w_core_exec": "0.0", "w_nonc_exec": "0.0",
                    "ret_510500": "0.0", "ret_512100": "0.0", "ret_510300": "0.0",
                    "nav_core_etf": "1.0", "nav_nonc_etf": "1.0",
                    "nav_bh_510300": "1.0", "nav_bh_510500": "1.0", "nav_bh_512100": "1.0",
                    "turn_core": "0.0", "turn_nonc": "0.0", "engine_hash": "abc",
                })
            bars = {
                "sh510500": dict(symbol="sh510500", date="2026-12-25", open=6.0, close=6.0, prev_close=6.0),
                "sh512100": dict(symbol="sh512100", date="2026-12-25", open=2.0, close=2.0, prev_close=2.0),
                "sh510300": dict(symbol="sh510300", date="2026-12-25", open=4.0, close=4.0, prev_close=4.0),
            }
            st = K2.settle_paper_nav(Path(td) / "sig.csv", np_, "2026-12-25", bars, "abc")
            self.assertEqual(st, "exists_skipped")
            rows = K2.load_csv_rows(np_)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["nav_core_db"], "1.0")
            self.assertEqual(rows[0]["nav_bh_eq"], "1.0")
            self.assertEqual(rows[0]["gap_days"], "0")
            self.assertEqual(rows[0]["engine_hash"], "abc")
            # Audited migration must create backup + migration log + valid row_hash chain!
            self.assertTrue(len(list(Path(td).glob("k2_paper_nav.pre_migrate_*.bak"))) == 1)
            self.assertTrue((Path(td) / "schema_migrations.log").is_file())
            self.assertTrue(K2.verify_k2_ledger_chain(np_, K2.PAPER_NAV_COLS, "date")["ok"])
            # Refuses any silent rewrite once row_hash exists!
            with self.assertRaises(RuntimeError):
                K2.ensure_csv_schema(np_, K2.PAPER_NAV_COLS + ["extra_col"])

    def test_nav_bh_eq_daily_rebalanced_and_ledger_tamper_detection(self):
        with tempfile.TemporaryDirectory() as td:
            sp, np_ = Path(td) / "sig.csv", Path(td) / "nav.csv"
            # Day 1: 510500 +10%, 512100 -10% -> daily-rebalanced 50/50 return = 0% (nav_bh_eq=1.0)
            # Day 2: 510500 +10%, 512100 +10% -> daily-rebalanced 50/50 return = +10% (nav_bh_eq=1.10)
            h5 = pd.DataFrame([
                dict(date_str="2026-12-23", open=10.0, close=10.0, prev_close=10.0),
                dict(date_str="2026-12-24", open=10.0, close=11.0, prev_close=10.0),
                dict(date_str="2026-12-25", open=11.0, close=12.1, prev_close=11.0),
            ])
            h10 = pd.DataFrame([
                dict(date_str="2026-12-23", open=10.0, close=10.0, prev_close=10.0),
                dict(date_str="2026-12-24", open=10.0, close=9.0, prev_close=10.0),
                dict(date_str="2026-12-25", open=9.0, close=9.9, prev_close=9.0),
            ])
            h3 = pd.DataFrame([
                dict(date_str="2026-12-23", open=10.0, close=10.0, prev_close=10.0),
                dict(date_str="2026-12-24", open=10.0, close=10.0, prev_close=10.0),
                dict(date_str="2026-12-25", open=10.0, close=10.0, prev_close=10.0),
            ])
            hists = {"sh510500": h5, "sh512100": h10, "sh510300": h3}
            K2.settle_paper_nav(sp, np_, "2026-12-23", {}, "h1", etf_histories=hists)
            K2.append_signal_ledger(sp, {"signal_date": "2026-12-23", "w_core": 0.0, "w_nonc": 0.0})
            K2.settle_paper_nav(sp, np_, "2026-12-24", {}, "h1", etf_histories=hists)
            K2.append_signal_ledger(sp, {"signal_date": "2026-12-24", "w_core": 0.0, "w_nonc": 0.0})
            K2.settle_paper_nav(sp, np_, "2026-12-25", {}, "h1", etf_histories=hists)
            rows = K2.load_csv_rows(np_)
            self.assertAlmostEqual(float(rows[-1]["nav_bh_eq"]), 1.10, places=5)
            self.assertTrue(K2.verify_k2_ledgers(sp, np_)["ok"])
            # Tamper 1 cell in paper_nav -> chain verification MUST fail!
            txt = np_.read_text(encoding="utf-8-sig").replace("1.1", "1.99", 1)
            np_.write_text(txt, encoding="utf-8-sig")
            self.assertFalse(K2.verify_k2_ledgers(sp, np_)["ok"])

    def test_acceptance_gate_accumulating_pass_and_fail_demote(self):
        # 1. Early (<12m & <20 switches) -> ACCUMULATING
        r_early = [
            {"date": "2026-12-25", "nav_core_etf": "1.0", "nav_core_db": "1.0",
             "nav_bh_510500": "1.0", "nav_bh_512100": "1.0", "turn_core": "0", "turn_db": "0"},
            {"date": "2027-01-10", "nav_core_etf": "1.05", "nav_core_db": "1.03",
             "nav_bh_510500": "1.02", "nav_bh_512100": "1.02", "turn_core": "0.3333", "turn_db": "0"},
        ]
        g1 = K2.evaluate_acceptance_gate(r_early)
        self.assertEqual(g1["status"], "ACCUMULATING")
        self.assertFalse(g1["gate_triggered"])

        # 2. >=20 switches + beats return + smaller drawdown -> PASS
        rows_pass = [{"date": "2026-12-25", "nav_core_etf": "1.0", "nav_core_db": "1.0",
                      "nav_bh_510500": "1.0", "nav_bh_512100": "1.0", "turn_core": "0", "turn_db": "0"}]
        dates = pd.bdate_range("2026-12-28", periods=25)
        for i, dt in enumerate(dates):
            # BH dips -15% then recovers to +5%; core dips -5% then rises to +12%
            bh = 0.85 if i == 10 else (1.05 if i == 24 else 1.0)
            co = 0.95 if i == 10 else (1.12 if i == 24 else 1.02)
            rows_pass.append({
                "date": str(dt.date()), "nav_core_etf": str(co), "nav_core_db": str(co),
                "nav_bh_510500": str(bh), "nav_bh_512100": str(bh), "turn_core": "0.3333", "turn_db": "0",
            })
        g2 = K2.evaluate_acceptance_gate(rows_pass)
        self.assertEqual(g2["status"], "PASS")
        self.assertTrue(g2["gate_triggered"])

        # 3. >=20 switches but lags BH return -> FAIL_DEMOTE_TO_SHADOW!
        rows_fail = [dict(r) for r in rows_pass]
        rows_fail[-1]["nav_core_etf"] = "1.01"  # below BH 1.05!
        g3 = K2.evaluate_acceptance_gate(rows_fail)
        self.assertEqual(g3["status"], "FAIL_DEMOTE_TO_SHADOW")
        self.assertIn("降级为影子", g3["verdict_text"])

    def test_split_anomaly_guard_blocks_corrupt_nav(self):
        with tempfile.TemporaryDirectory() as td:
            sp, np_ = Path(td) / "sig.csv", Path(td) / "nav.csv"
            d0 = pd.DataFrame([dict(date_str="2026-12-24", open=6.0, close=6.0, prev_close=6.0)])
            K2.settle_paper_nav(sp, np_, "2026-12-24", {}, "h1", etf_histories={"sh510500": d0, "sh512100": d0, "sh510300": d0})
            K2.append_signal_ledger(sp, {"signal_date": "2026-12-24", "w_core": 1.0, "w_nonc": 0.0})
            # Simulate unadjusted 3-for-1 ETF split (-66% overnight gap) -> MUST block!
            d1 = pd.DataFrame([
                dict(date_str="2026-12-24", open=6.0, close=6.0, prev_close=6.0),
                dict(date_str="2026-12-25", open=2.0, close=2.05, prev_close=6.0),
            ])
            with self.assertRaises(ValueError):
                K2.settle_paper_nav(sp, np_, "2026-12-25", {}, "h1", etf_histories={"sh510500": d1, "sh512100": d1, "sh510300": d1})

    def test_compute_stock_open_lots_blocks_open_below_stop(self):
        bad = K2.compute_stock_open_lots(150_000.0, "sh600001", open_price=9.90, stop_price=10.00)
        self.assertEqual(bad["action"], "放弃")
        self.assertEqual(bad["shares"], 0)
        ok = K2.compute_stock_open_lots(150_000.0, "sh600001", open_price=10.50, stop_price=10.00)
        self.assertEqual(ok["action"], "可开仓")
        self.assertEqual(ok["shares"], 3000)

    def test_repro_data_integrity(self):
        repro_dir = HERE / "repro_data"
        for fn in ("market_breadth_history.csv", "etf_510500.csv", "etf_512100.csv", "etf_510300.csv", "s1_stock_sleeve_nav.csv"):
            fp = repro_dir / fn
            self.assertTrue(fp.is_file(), f"Missing repro file: {fp}")
            df = pd.read_csv(fp)
            self.assertGreater(len(df), 2000)
            self.assertTrue(pd.to_datetime(df["date"]).is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main(verbosity=2)
