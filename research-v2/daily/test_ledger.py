#!/usr/bin/env python3
"""ledger.py 合成信号测试（全部在临时目录跑，不碰真实账本）。
运行: python3 daily/test_ledger.py
"""
import csv
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ledger as L

PASS = []


def check(name, cond, detail=""):
    assert cond, f"FAIL {name} {detail}"
    PASS.append(name)
    print(f"ok {len(PASS):2d} {name} {detail}")


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    tmp = tempfile.mkdtemp(prefix="ledger_test_")
    raw = os.path.join(tmp, "raw_signal_ledger.csv")
    exe = os.path.join(tmp, "executable_ledger.csv")
    REC = "2026-12-22T22:05:00+08:00"

    # --- definition_hash 与 signals.py 内容一致 ---
    import hashlib
    expect = hashlib.sha256(open(L.SIGNALS_PY, "rb").read()).hexdigest()
    check("definition_hash=signals.py sha256",
          L.definition_hash() == expect, expect[:12])

    # --- extract_new_signals: 只取 cut 当日，三形态字段映射 ---
    scan = dict(cut="2026-12-22",
                platform_sig=[dict(sym="sh600001", date="2026-12-22",
                                   name="甲", E=10.5, P=10.0),
                              dict(sym="sh600002", date="2026-12-21",
                                   name="旧", E=9.0, P=8.5)],
                trough_sig=[dict(sym="sz000001", date="2026-12-22",
                                 name="乙", close=20.0, stop=17.5,
                                 pending_buy=True)],
                vcp_sig=[dict(sym="sz300001", date="2026-12-22", name="丙",
                              close=30.0, pivot=29.0, stop=27.0)])
    sigs = L.extract_new_signals(scan)
    check("extract 只取当日新确认", len(sigs) == 3, f"n={len(sigs)}")
    by_pat = {s["pattern"]: s for s in sigs}
    check("平台 E/P 映射", by_pat["平台"]["confirm_price"] == 10.5
          and by_pat["平台"]["invalid_price"] == 10.0
          and by_pat["平台"]["code"] == "600001")
    check("trough close/stop 映射", by_pat["trough"]["confirm_price"] == 20.0
          and by_pat["trough"]["invalid_price"] == 17.5)
    check("VCP close/stop 映射(非pivot)",
          by_pat["VCP"]["invalid_price"] == 27.0)
    check("空名单 extract", L.extract_new_signals(
        dict(cut="2026-12-22", platform_sig=[], trough_sig=[],
             vcp_sig=[])) == [])

    # --- append_raw 入账 + 幂等 ---
    r1 = L.append_raw(sigs, recorded_at=REC, path=raw)
    check("append_raw 新增3", len(r1["added"]) == 3
          and not r1["skipped_duplicates"])
    got = rows(raw)
    check("原始账3行字段齐", len(got) == 3
          and got[0]["recorded_at"] == REC
          and got[0]["definition_hash"] == expect)
    before = open(raw, "rb").read()
    r2 = L.append_raw(sigs, recorded_at="2026-12-23T22:05:00+08:00",
                      path=raw)
    check("重复入账幂等跳过3", len(r2["added"]) == 0
          and len(r2["skipped_duplicates"]) == 3)
    check("重复入账文件逐字不变", open(raw, "rb").read() == before)
    r3 = L.append_raw(sigs + sigs[:1], recorded_at=REC, path=raw)
    check("同批重复也幂等", len(r3["added"]) == 0
          and len(rows(raw)) == 3)
    r4 = L.append_raw([], recorded_at=REC, path=raw)
    check("空信号入账不写假行", r4["added"] == []
          and open(raw, "rb").read() == before)

    # --- classify_executable 四状态 + 取消 ---
    check("开盘>失效位 可执行",
          L.classify_executable(10.6, 10.0)[0] == "可执行")
    check("开盘<=失效位 放弃(跳空)",
          L.classify_executable(9.9, 10.0)[0] == "放弃")
    check("开盘=失效位 放弃(边界)",
          L.classify_executable(10.0, 10.0)[0] == "放弃")
    check("一字涨停 未成交",
          L.classify_executable(11.55, 10.0,
                                limit_up_one_word=True)[0] == "未成交")
    check("停牌 等待",
          L.classify_executable(None, 10.0, suspended=True)[0] == "等待")
    check("停牌超5日 取消",
          L.classify_executable(None, 10.0, suspended=True,
                                wait_days=6)[0] == "取消")

    # --- append_executable: 三笔分别 放弃/未成交/等待→可执行 ---
    base = [dict(signal_date=s["signal_date"], code=s["code"],
                 sym=s["sym"], name=s["name"], pattern=s["pattern"],
                 invalid_price=s["invalid_price"]) for s in sigs]
    e1 = L.append_executable([
        dict(base[0], check_date="2026-12-23", open_price=9.9),   # 平台跳空放弃
        dict(base[2], check_date="2026-12-23", open_price=33.0,
             limit_up_one_word=True),                              # VCP未成交
        dict(base[1], check_date="2026-12-23", open_price=None,
             suspended=True, wait_days=1),                         # trough停牌等待
    ], recorded_at=REC, path=exe)
    check("append_executable 新增3状态行", len(e1["added"]) == 3)
    statuses = {r["pattern"]: r["status"] for r in rows(exe)}
    check("状态判定落账", statuses == {"平台": "放弃", "VCP": "未成交",
                                       "trough": "等待"}, str(statuses))
    pend = L.pending_executable(raw, exe)
    check("pending 只剩等待中的trough", len(pend) == 1
          and pend[0]["pattern"] == "trough" and pend[0]["wait_days"] == 1)
    e2 = L.append_executable([
        dict(base[1], check_date="2026-12-24", open_price=20.4)],
        recorded_at=REC, path=exe)
    check("复牌后追加可执行", len(e2["added"]) == 1
          and L.pending_executable(raw, exe) == [])
    e3 = L.append_executable([
        dict(base[1], check_date="2026-12-24", open_price=20.4)],
        recorded_at=REC, path=exe)
    check("状态行重复幂等", len(e3["added"]) == 0
          and len(e3["skipped_duplicates"]) == 1)
    e4 = L.append_executable([
        dict(base[0], check_date="2026-12-25", open_price=11.0)],
        recorded_at=REC, path=exe)
    check("终局后拒绝再判", len(e4["added"]) == 0
          and len(e4["skipped_terminal"]) == 1
          and len(rows(exe)) == 4)
    check("原始账全程未被可执行判定回改",
          open(raw, "rb").read() == before)

    # --- replay_check ---
    same = L.replay_check(sigs, list(sigs))
    check("回放一致", same["consistent"] and same["common"] == 3)
    shrunk = L.replay_check(sigs, sigs[:2])  # 重扫消失一笔（重绘场景）
    check("回放差异报警:昨日有今日无",
          not shrunk["consistent"]
          and len(shrunk["only_in_yesterday"]) == 1
          and shrunk["differences"][0]["reason_category"].startswith("待分类"),
          str(shrunk["only_in_yesterday"]))
    grown = L.replay_check(sigs[:2], sigs)
    check("回放差异报警:今日多出",
          not grown["consistent"] and len(grown["only_in_today"]) == 1)
    check("回放双空一致", L.replay_check([], [])["consistent"])

    # --- 坏行整批拒绝，不写半截 ---
    bad_raw = os.path.join(tmp, "bad.csv")
    try:
        L.append_raw([sigs[0], dict(signal_date="2026-12-22", code="600009",
                                    pattern="平台")],  # 缺价格字段
                     recorded_at=REC, path=bad_raw)
        check("坏行应抛错", False)
    except ValueError:
        check("坏行整批拒绝(文件未建/无行)",
              not os.path.exists(bad_raw) or rows(bad_raw) == [])

    # --- ensure_ledgers 只建表头、不截断已有 ---
    raw2 = os.path.join(tmp, "r2.csv"); exe2 = os.path.join(tmp, "e2.csv")
    made = L.ensure_ledgers(raw2, exe2)
    check("ensure 建表头", made == dict(raw_created=True, exec_created=True)
          and rows(raw2) == [] and rows(exe2) == [])
    again = L.ensure_ledgers(raw, exe)
    check("ensure 不截断已有账", again == dict(raw_created=False,
                                               exec_created=False)
          and len(rows(raw)) == 3 and len(rows(exe)) == 4)

    print(f"\n全部 {len(PASS)} 项通过（临时目录 {tmp}，真实账本未碰）")


if __name__ == "__main__":
    main()
