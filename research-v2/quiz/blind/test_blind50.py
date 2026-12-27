#!/usr/bin/env python3
"""Unit tests for zero-plaintext blind50 trainer, PBKDF2/HMAC answer sealing, and grading CLI."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import make_blind50 as MB  # noqa: E402
import grade_blind50 as GB  # noqa: E402


class TestBlind50Security(unittest.TestCase):
    def test_seal_unseal_roundtrip_and_tamper_rejection(self):
        payload = {
            "seed": 20261226,
            "n": 2,
            "cases": [
                {"case": 1, "sym": "sh600001", "name": "甲", "form": "平台均衡", "signal_date": "2024-01-02",
                 "stop_width_pct": 3.5, "rs_dd60_pct": -5.0, "outcome_60d": "先摸+10%", "r": 2.5},
                {"case": 2, "sym": "sz000002", "name": "乙", "form": "VCP严格", "signal_date": "2024-03-04",
                 "stop_width_pct": 6.0, "rs_dd60_pct": -8.0, "outcome_60d": "先摸止损", "r": -1.0},
            ],
        }
        sealed = MB.seal_answers_payload(payload, "SecretPass#2026")
        raw_str = json.dumps(sealed, ensure_ascii=False)
        # No plaintext answer leakage inside sealed file!
        self.assertNotIn("sh600001", raw_str)
        self.assertNotIn("先摸+10%", raw_str)

        # Correct key decrypts identically
        opened = MB.unseal_answers_payload(sealed, "SecretPass#2026")
        self.assertEqual(opened, payload)

        # Wrong passphrase rejected
        with self.assertRaises(ValueError):
            MB.unseal_answers_payload(sealed, "WrongPass")

        # Tampered ciphertext rejected by HMAC
        bad = dict(sealed, ciphertext_b64="A" + sealed["ciphertext_b64"][1:])
        with self.assertRaises(ValueError):
            MB.unseal_answers_payload(bad, "SecretPass#2026")

    def test_trainer_html_contains_zero_answers(self):
        sample = [
            {"case": 1, "sym": "sh600777", "name": "秘密测试股", "form": "平台均衡", "signal_date": "2024-12-02",
             "stop_width_pct": 3.2, "rs_dd60_pct": -28.3, "outcome_60d": "先摸止损", "r": -1.0},
        ]
        html = MB.build_trainer_html(sample, 20261226)
        for secret in ("ANS_B64", "sh600777", "秘密测试股", "2024-12-02", "先摸止损"):
            self.assertNotIn(secret, html)
        # Statistical power / MDE disclosure MUST be explicitly annotated!
        self.assertIn("统计功效", html)
        self.assertIn("MDE", html)
        self.assertIn("粗筛", html)

        # Also assert the actual generated trainer file on disk has zero plaintext answers + power note!
        if MB.TRAINER_HTML.is_file():
            disk_html = MB.TRAINER_HTML.read_text(encoding="utf8")
            self.assertNotIn("ANS_B64", disk_html)
            self.assertNotIn("outcome_60d", disk_html)
            self.assertIn("Seed 20261227", disk_html)  # rotated away from spoiled 20261226!
            self.assertIn("统计功效", disk_html)
            self.assertIn("MDE", disk_html)
            # All 50 anonymized charts must be present on disk (tracked in repo)
            self.assertEqual(len(list(MB.OUT_IMG_DIR.glob("case*.png"))), 50)
        self.assertFalse(MB.LEGACY_PLAIN_ANS.exists())

    def test_power_profile_and_grade_significance(self):
        pp = MB.compute_pool_power_profile([2.5, -1.0, -1.0, 4.0, -1.0, 1.5, -1.0, 0.2, 3.0, -1.0, 0.5, -1.0], n_cases=50)
        self.assertGreater(pp["mde_r_1s"], 0.8)
        self.assertGreater(pp["req_n_030r"], 200)
        # Noisy 10v10 split with modest +0.3R diff must be marked statistically insignificant!
        sig = GB.compute_grade_significance(
            [2.0, -1.0, -1.0, 3.0, -1.0, 0.5, -1.0, 1.0, -1.0, 0.5],
            [1.5, -1.0, -1.0, 2.5, -1.0, 0.2, -1.0, 1.0, -1.0, 0.3],
            [2.0, -1.0, -1.0, 3.0, -1.0, 0.5, -1.0, 1.0, -1.0, 0.5,
             1.5, -1.0, -1.0, 2.5, -1.0, 0.2, -1.0, 1.0, -1.0, 0.3],
            n_perm=1000,
        )
        self.assertTrue(sig["testable"])
        self.assertGreater(sig["p_perm_one_sided"], 0.10)
        self.assertIn("统计不显著", sig["verdict"])

    def test_grader_refuses_incomplete_and_scores_complete(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload = {
                "seed": 1,
                "n": 2,
                "cases": [
                    {"case": 1, "sym": "sh600001", "name": "甲", "form": "平台均衡", "signal_date": "2024-01-02",
                     "outcome_60d": "先摸+10%", "r": 3.0},
                    {"case": 2, "sym": "sz000002", "name": "乙", "form": "VCP严格", "signal_date": "2024-03-04",
                     "outcome_60d": "先摸止损", "r": -1.0},
                ],
            }
            sp = root / "sealed.json"
            sp.write_text(json.dumps(MB.seal_answers_payload(payload, "pw")), encoding="utf8")

            # Incomplete (1/2) -> refused by default!
            dp = root / "dec.csv"
            with dp.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["case", "form", "decision", "reason_tag", "note", "decided_at"])
                w.writerow([1, "平台均衡", "买", "形态扎实", "", "2026-12-26T10:00:00Z"])
                w.writerow([2, "VCP严格", "", "", "", ""])
            with self.assertRaises(ValueError):
                GB.grade_decisions(dp, sealed_path=sp, passphrase="pw")

            # Complete (2/2) -> accurate Subjective Alpha: buy=+3.0R, all=+1.0R -> alpha=+2.0R!
            with dp.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["case", "form", "decision", "reason_tag", "note", "decided_at"])
                w.writerow([1, "平台均衡", "买", "形态扎实", "", "2026-12-26T10:00:00Z"])
                w.writerow([2, "VCP严格", "不买", "止损太宽", "", "2026-12-26T10:01:00Z"])
            res = GB.grade_decisions(dp, sealed_path=sp, passphrase="pw")
            self.assertAlmostEqual(res["alpha_vs_all"], 2.0, places=4)
            self.assertAlmostEqual(res["alpha_vs_skip"], 4.0, places=4)
            self.assertIn("形态扎实", res["by_tag"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
