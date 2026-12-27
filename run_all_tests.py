#!/usr/bin/env python3
"""仓库全量独立自检入口（零本地私有数据依赖，支持任意干净 clone 与 GitHub Actions CI）。

用法：
  python -X utf8 -B run_all_tests.py

校验内容（任一失败即返回非零退出码）：
  1. `py_compile` (`-W error`) 零语法警告编译全部核心脚本；
  2. 5 组 unittest 套件（口径一事件核查 / 三本账防篡改与补账 / 运维监控 / 盲测加密与功效 / 口径二引擎）；
  3. 2 组历史脚本测试（ledger.py 78 项 + build_report.py 23+ 项）；
  4. 口径二随库数据独立复现（systematic_k2/reproduce_k2.py），核验纯ETF与双引擎口径数字。
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent

COMPILE_TARGETS = [
    "run_all_tests.py",
    "research-v2/daily/event_risk.py",
    "research-v2/daily/ledger_sync.py",
    "research-v2/daily/record_decision.py",
    "research-v2/daily/ops_monitor.py",
    "research-v2/daily/test_event_risk.py",
    "research-v2/daily/test_ledger_sync.py",
    "research-v2/daily/test_ops_monitor.py",
    "research-v2/quiz/blind/make_blind50.py",
    "research-v2/quiz/blind/grade_blind50.py",
    "research-v2/quiz/blind/test_blind50.py",
    "systematic_k2/k2_engine.py",
    "systematic_k2/run_k2_daily.py",
    "systematic_k2/calc_open_lots.py",
    "systematic_k2/reproduce_k2.py",
    "systematic_k2/test_k2_engine.py",
]

UNITTEST_SUITES = [
    "research-v2/daily/test_event_risk.py",
    "research-v2/daily/test_ledger_sync.py",
    "research-v2/daily/test_ops_monitor.py",
    "research-v2/quiz/blind/test_blind50.py",
    "systematic_k2/test_k2_engine.py",
]

SCRIPT_SUITES = [
    "research-v2/daily/test_ledger.py",
    "research-v2/daily/test_build_report.py",
]


def _run(cmd: list[str], cwd: Path = REPO) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    elapsed = time.perf_counter() - t0
    out = (p.stdout or "") + ("\n" + p.stderr if p.stderr else "")
    return p.returncode, out, elapsed


def main() -> int:
    py = sys.executable
    rows: list[tuple[str, str, int, float, bool]] = []
    any_fail = False

    # 1. Strict py_compile (-W error)
    rc, out, dt = _run([py, "-X", "utf8", "-B", "-W", "error", "-m", "py_compile", *COMPILE_TARGETS])
    ok = rc == 0
    rows.append(("py_compile (-W error)", "compile", len(COMPILE_TARGETS), dt, ok))
    if not ok:
        any_fail = True
        print("[FAIL] py_compile:\n" + out, file=sys.stderr)

    # 2. Unittest suites
    ut_total = 0
    for rel in UNITTEST_SUITES:
        rc, out, dt = _run([py, "-X", "utf8", "-B", rel])
        m = re.search(r"Ran\s+(\d+)\s+test", out)
        cnt = int(m.group(1)) if m else 0
        ok = (rc == 0) and (cnt > 0)
        ut_total += cnt
        rows.append((rel, "unittest", cnt, dt, ok))
        if not ok:
            any_fail = True
            print(f"[FAIL] {rel} (rc={rc}):\n{out}", file=sys.stderr)

    # 3. Standalone check-based test scripts
    sc_total = 0
    for rel in SCRIPT_SUITES:
        rc, out, dt = _run([py, "-X", "utf8", "-B", rel])
        m = re.search(r"全部\s+(\d+)\s+项通过", out)
        cnt = int(m.group(1)) if m else len(re.findall(r"^ok\s+\d+\s+", out, re.MULTILINE))
        ok = (rc == 0) and (cnt > 0)
        sc_total += cnt
        rows.append((rel, "checks", cnt, dt, ok))
        if not ok:
            any_fail = True
            print(f"[FAIL] {rel} (rc={rc}):\n{out}", file=sys.stderr)

    # 4. Standalone K2 backtest reproduction from tracked repro_data/*.csv
    rc, out, dt = _run([py, "-X", "utf8", "-B", "systematic_k2/reproduce_k2.py"])
    must_tokens = ["k2_v1.0_frozen_20261226", "+7.22%", "+8.16%", "-20.02%", "0.373"]
    missing = [tok for tok in must_tokens if tok not in out]
    ok = (rc == 0) and (not missing)
    rows.append(("systematic_k2/reproduce_k2.py", "repro", len(must_tokens), dt, ok))
    if not ok:
        any_fail = True
        print(f"[FAIL] reproduce_k2.py (rc={rc}, missing={missing}):\n{out}", file=sys.stderr)

    # Summary table
    print("=" * 82)
    print(f"{'Suite':44s} {'Type':10s} {'Count':>6s} {'Time':>7s} {'Status':>8s}")
    print("-" * 82)
    for name, kind, cnt, dt_s, passed in rows:
        st = "PASS" if passed else "FAIL"
        print(f"{name:44s} {kind:10s} {cnt:6d} {dt_s:6.2f}s {st:>8s}")
    print("-" * 82)
    print(
        f"TOTAL: unittest={ut_total} | script_checks={sc_total} | combined={ut_total + sc_total} | "
        f"compile={len(COMPILE_TARGETS)} files | repro_assertions={len(must_tokens)} | "
        f"RESULT={'ALL PASS' if not any_fail else 'FAILED'}"
    )
    print("=" * 82)
    return 0 if not any_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
