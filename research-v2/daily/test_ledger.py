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

    # --- 价格校验 → 待核验（NaN/Inf/非正/缺失/无法解析）---
    NAN, INF = float("nan"), float("inf")
    for label, op, inv in [
            ("开盘NaN", NAN, 10.0), ("开盘+Inf", INF, 10.0),
            ("开盘-Inf", -INF, 10.0), ("开盘0", 0.0, 10.0),
            ("开盘负", -1.0, 10.0), ("开盘缺失", None, 10.0),
            ("开盘字符串nan", "nan", 10.0), ("开盘无法解析", "abc", 10.0),
            ("开盘布尔", True, 10.0),
            ("失效NaN", 10.6, NAN), ("失效+Inf", 10.6, INF),
            ("失效0", 10.6, 0.0), ("失效负", 10.6, -3.0),
            ("失效缺失", 10.6, None)]:
        st, rs = L.classify_executable(op, inv)
        check(f"{label}→待核验", st == "待核验" and "待核验" in rs, rs)
    check("待核验非终局", "待核验" in L.ALL_STATUSES
          and "待核验" not in L.TERMINAL_STATUSES)
    check("一字涨停+开盘NaN→待核验(不判未成交)",
          L.classify_executable(NAN, 10.0,
                                limit_up_one_word=True)[0] == "待核验")
    check("停牌开盘NaN不校验→等待",
          L.classify_executable(NAN, 10.0, suspended=True)[0] == "等待")
    check("停牌失效NaN→待核验(不被等待掩盖)",
          L.classify_executable(None, NAN, suspended=True)[0] == "待核验")
    check("停牌超5日+失效Inf→待核验(不判取消)",
          L.classify_executable(None, INF, suspended=True,
                                wait_days=6)[0] == "待核验")

    # 原始账坏价整批拒绝（Inf 以前能过 >0 检查）
    for label, bad in [("确认价Inf", dict(confirm_price=INF)),
                       ("失效价NaN", dict(invalid_price=NAN)),
                       ("确认价0", dict(confirm_price=0))]:
        try:
            L.append_raw([dict(sigs[0], **bad)], recorded_at=REC,
                         path=os.path.join(tmp, "bad2.csv"))
            check(f"原始账{label}应抛错", False)
        except ValueError:
            check(f"原始账{label}拒绝入账", True)

    # --- append_executable 待核验落账 + 修正后可再判终局 ---
    exe2 = os.path.join(tmp, "exe2.csv")
    v1 = L.append_executable([
        dict(base[0], check_date="2026-12-23", open_price=NAN)],
        recorded_at=REC, path=exe2)
    got2 = rows(exe2)
    check("待核验落账+返回值报告", len(v1["added"]) == 1
          and len(v1["pending_verification"]) == 1
          and got2[0]["status"] == "待核验"
          and got2[0]["open_price"] == "nan"
          and "开盘价为NaN" in got2[0]["reason"], str(got2))
    pend2 = {p["code"]: p for p in L.pending_executable(raw, exe2)}
    check("待核验仍在pending且verify_days=1",
          pend2[base[0]["code"]]["verify_days"] == 1
          and pend2[base[0]["code"]]["wait_days"] == 0)
    v2 = L.append_executable([  # 同日数据修正，再判终局
        dict(base[0], check_date="2026-12-23", open_price=10.6)],
        recorded_at=REC, path=exe2)
    check("待核验修正后同日判可执行", len(v2["added"]) == 1
          and rows(exe2)[-1]["status"] == "可执行"
          and base[0]["code"] not in
          {p["code"] for p in L.pending_executable(raw, exe2)})
    # 预判状态带坏价：原状态不采信，改判待核验
    v3 = L.append_executable([
        dict(base[1], check_date="2026-12-23", status="可执行",
             open_price=INF)],
        recorded_at=REC, path=exe2)
    check("预判可执行+开盘Inf→改判待核验",
          rows(exe2)[-1]["status"] == "待核验"
          and "原状态「可执行」未采信" in rows(exe2)[-1]["reason"]
          and len(v3["pending_verification"]) == 1)
    # 预判等待（停牌语义）开盘 NaN 不改判；预判待核验可直接入账
    L.append_executable([
        dict(base[2], check_date="2026-12-23", status="等待",
             open_price=NAN)], recorded_at=REC, path=exe2)
    check("预判等待+开盘NaN保持等待", rows(exe2)[-1]["status"] == "等待")
    L.append_executable([
        dict(base[2], check_date="2026-12-24", status="待核验",
             reason="数据源异常")], recorded_at=REC, path=exe2)
    check("预判待核验直接入账", rows(exe2)[-1]["status"] == "待核验")

    # --- 执行日期早于信号日期：整批拒绝入账 ---
    exe3 = os.path.join(tmp, "exe3.csv")
    try:
        L.append_executable([
            dict(base[0], check_date="2026-12-23", open_price=10.6),
            dict(base[1], check_date="2026-12-21", open_price=20.4)],
            recorded_at=REC, path=exe3)  # 第二行 check 早于 signal
        check("日期倒挂应抛错", False)
    except ValueError as e:
        check("执行日期早于信号日期整批拒绝(好行也不写)",
              "早于信号日期" in str(e)
              and (not os.path.exists(exe3) or rows(exe3) == []), str(e))
    for label, row in [
            ("check日期不存在", dict(base[0], check_date="2026-02-30",
                                     open_price=10.6)),
            ("signal日期格式坏", dict(base[0], signal_date="2026/12/22",
                                      check_date="2026-12-23",
                                      open_price=10.6))]:
        try:
            L.append_executable([row], recorded_at=REC, path=exe3)
            check(f"{label}应抛错", False)
        except ValueError:
            check(f"{label}拒绝入账", True)
    same_day = L.append_executable([
        dict(base[0], check_date="2026-12-22", open_price=10.6)],
        recorded_at=REC, path=exe3)
    check("执行日期=信号日期不拒(仅早于拒绝)", len(same_day["added"]) == 1)

    # --- replay_check 字段比对 ---
    full = dict(signal_date="2026-12-22", code="600001", sym="sh600001",
                name="甲", pattern="平台", confirm_price=10.5,
                invalid_price=10.0, anchor_date="2026-12-03",
                risk_width=(10.5 - 10.0) / 10.5,
                strategy_version="v1")
    check("回放全字段相同一致",
          L.replay_check([full], [dict(full)])["consistent"])
    for field, changed in [("confirm_price", 10.51),
                           ("invalid_price", 9.99),
                           ("anchor_date", "2026-12-04"),
                           ("risk_width", 0.06),
                           ("strategy_version", "v2")]:
        r = L.replay_check([full], [dict(full, **{field: changed})])
        check(f"回放字段不一致报警:{field}",
              not r["consistent"] and r["common"] == 1
              and [d["field"] for d in r["field_differences"]] == [field]
              and r["only_in_yesterday"] == []
              and r["only_in_today"] == [],
              str(r["field_differences"]))
    # 别名跨形态可比：scan 行(E/P/t0_date/width/definition_hash)
    # vs 归一化行(confirm/invalid/anchor/risk_width/strategy_version)
    scan_row = dict(sym="sh600001", date="2026-12-22", name="甲",
                    pattern="平台", E=10.5, P=10.0,
                    t0_date="2026-12-03", width=(10.5 - 10.0) / 10.5,
                    definition_hash="v1")
    check("回放别名字段等价一致",
          L.replay_check([scan_row], [full])["consistent"])
    # 原始账 4 位小数舍入噪声不报警，1 分钱变化报警
    check("回放价格舍入差5e-5不报警",
          L.replay_check([full], [dict(full, confirm_price=10.50005,
                                       risk_width=full["risk_width"])])
          ["consistent"])
    # 风险宽度未给时由确认/失效价推导比对
    no_width = {k: v for k, v in full.items() if k != "risk_width"}
    r = L.replay_check([no_width], [dict(no_width, invalid_price=9.5)])
    check("回放推导风险宽度随失效价变化报警",
          [d["field"] for d in r["field_differences"]]
          == ["invalid_price", "risk_width"], str(r["field_differences"]))
    # 字段只在一边：不判不一致，但明示未比（原始账 vs extract 形态）
    no_version = {k: v for k, v in full.items()
                  if k != "strategy_version"}
    r = L.replay_check([full], [no_version])
    check("回放单边缺字段不报警但记uncompared",
          r["consistent"] and r["uncompared_fields"] == [
              dict(key=("2026-12-22", "600001", "平台"),
                   field="strategy_version", present_in="昨日")],
          str(r["uncompared_fields"]))
    # 两边同为 NaN/Inf 不是一致
    for label, bad in [("NaN", NAN), ("Inf", INF)]:
        r = L.replay_check([dict(full, confirm_price=bad)],
                           [dict(full, confirm_price=bad)])
        check(f"回放两边同为{label}仍报警",
              not r["consistent"]
              and "confirm_price" in
              [d["field"] for d in r["field_differences"]])
    # 既定接线形态：昨日原始账行(字符串价+definition_hash)
    # vs 今日 extract 行(全精度价、无版本/锚点) 不误报
    r = L.replay_check(rows(raw), sigs)
    check("回放原始账行vs extract行一致",
          r["consistent"] and r["common"] == 3
          and {u["field"] for u in r["uncompared_fields"]}
          == {"strategy_version"}, str(r["uncompared_fields"]))
    # 同名单重复键报警，不静默覆盖
    r = L.replay_check([full, dict(full, confirm_price=99.0)], [full])
    check("回放昨日名单重复键报警",
          not r["consistent"] and len(r["duplicates"]) == 1
          and r["field_differences"] == [], str(r["duplicates"]))

    print(f"\n全部 {len(PASS)} 项通过（临时目录 {tmp}，真实账本未碰）")


if __name__ == "__main__":
    main()
