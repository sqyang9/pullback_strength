#!/usr/bin/env python3
"""Unit & Anti-Lookahead Verification Suite for systematic_k2 (口径二双引擎)."""
from __future__ import annotations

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
        """Appending arbitrary future bars must NEVER alter historical signals (strict causality)."""
        df_full = self._sample_market(100)
        res_full = K2.compute_macro_signals(df_full)
        for cut_idx in [30, 50, 75]:
            df_trunc = df_full.iloc[:cut_idx].copy()
            res_trunc = K2.compute_macro_signals(df_trunc)
            for col in ["b_ma5", "b_ma10", "b_ma20", "r20", "s5", "s10", "s20", "w_core", "w_nonc"]:
                a = res_full[col].iloc[:cut_idx].values
                b = res_trunc[col].values
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)

    def test_hysteresis_min_hold_and_override(self):
        b = np.array([0.40, 0.45, 0.42, 0.35, 0.85, 0.70])
        ma = np.array([0.40, 0.40, 0.44, 0.40, 0.88, 0.80])
        # i=0: 0; i=1: 0.45 > 0.41 -> 1 (hold=1); i=2: 0.42 < 0.43 but hold=1 < 2 -> stays 1 (hold=2);
        # i=3: 0.35 < 0.39 and hold=2 >= 2 -> 0; i=4: 0.85 > 0.80 -> override 1 (hold=1);
        # i=5: 0.70 < 0.79 but hold=1 < 2 -> stays 1
        st = K2.hysteresis_ma_state(b, ma, hi_thr=0.80, band=0.01, min_hold=2)
        np.testing.assert_array_equal(st, np.array([0., 1., 1., 0., 1., 1.]))

    def test_etf_lot_sizing(self):
        orders = K2.compute_etf_orders(150_000.0, 2.0 / 3.0, {"sh510500": 6.0, "sh512100": 2.5})
        # Target = 150k * (2/3) * 0.5 = 50,000 each
        # 510500: floor(50000 / 6.0 / 100)*100 = 8300 shares
        # 512100: floor(50000 / 2.5 / 100)*100 = 20000 shares
        self.assertEqual(orders[0]["target_shares"], 8300)
        self.assertEqual(orders[1]["target_shares"], 20000)

    def test_stock_sector_dedup_and_cap(self):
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
            "sh600002": ("BK001", "半导体"),  # same sector as 600001 -> must be blocked!
            "sz000001": ("BK002", "银行"),    # same sector as open position -> must be blocked!
        }
        open_pos = [{"sym": "sz000002", "sector": "BK002"}]
        res = K2.extract_stock_candidates_for_cut(
            scan_res, "2026-12-25", sec_map, open_pos, stock_sleeve_capital=150_000.0, cap=5, max_per_sector=1
        )
        by_sym = {r["sym"]: r for r in res}
        self.assertEqual(by_sym["sh600001"]["action"], "可开仓")
        self.assertEqual(by_sym["sh600002"]["action"], "跳过")
        self.assertIn("行业去重", by_sym["sh600002"]["reason"])
        self.assertEqual(by_sym["sz000001"]["action"], "跳过")
        self.assertIn("行业去重", by_sym["sz000001"]["reason"])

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
            self.assertEqual(K2.append_signal_ledger(sp, {"signal_date": "2026-12-24", "w_core": 1.0, "w_nonc": 0.0}), "appended")
            # Idempotent re-write
            self.assertEqual(K2.append_signal_ledger(sp, {"signal_date": "2026-12-24", "w_core": 0.0, "w_nonc": 0.0}), "exists_skipped")
            # Out-of-order rejection
            with self.assertRaises(ValueError):
                K2.append_signal_ledger(sp, {"signal_date": "2026-12-23", "w_core": 0.0, "w_nonc": 0.0})
            # Day 2: both ETFs open flat then rally +2% intraday -> core_etf (w=1.0) should gain +2% minus 0.05% half-RT fee!
            bars_d2 = {
                "sh510500": dict(symbol="sh510500", date="2026-12-25", open=6.0, close=6.12, prev_close=6.0),
                "sh512100": dict(symbol="sh512100", date="2026-12-25", open=2.0, close=2.04, prev_close=2.0),
                "sh510300": dict(symbol="sh510300", date="2026-12-25", open=4.0, close=4.00, prev_close=4.0),
            }
            self.assertEqual(K2.settle_paper_nav(sp, np_, "2026-12-25", bars_d2, "h1", fee_rt=0.001), "settled")
            rows = K2.load_csv_rows(np_)
            self.assertEqual(len(rows), 2)
            # (1 - 0.0005) * 1.02 = 1.01949
            self.assertAlmostEqual(float(rows[-1]["nav_core_etf"]), 1.01949, places=5)
            # NonC stayed 0% -> 1.0000
            self.assertAlmostEqual(float(rows[-1]["nav_nonc_etf"]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
