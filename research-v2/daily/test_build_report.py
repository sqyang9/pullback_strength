#!/usr/bin/env python3
"""build_report.py 主观账聚合/口径标注测试（合成账本 + 真实历史报告回归）。
运行: python3 daily/test_build_report.py
覆盖 2026-12-22 三项修复:
  1. 持仓成本按独立周期：清仓后重开，成本/买入日/持仓天数/止损/形态/已实现全重置；
  2. 历史报告过滤报告日期之后的交易（报告日当天含）；
  3. VCP 结构止损 vs 回测固定7.5%、移动线盘中最高价 vs 最高收盘价，文案标注不互用。
冻结定义不在本文件测试范围（signals.py 未动）。"""
import os
import subprocess
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_report as B  # 导入不得生成报告（main 有 __main__ 守卫）

PASS = []


def check(name, cond, detail=""):
    assert cond, f"FAIL {name} {detail}"
    PASS.append(name)
    print(f"ok {len(PASS):2d} {name} {detail}")


def tx(rows, with_remaining=True):
    """合成账本 DataFrame，列名与 quiz/subjective_trades.csv 一致。"""
    cols = ["日期", "代码", "名称", "动作", "形态状态", "成交价", "股数",
            "剩余股数", "止损", "已实现盈亏元"]
    df = pd.DataFrame(rows, columns=cols)
    return df if with_remaining else df.drop(columns=["剩余股数"])


def one(positions, code="600001"):
    got = [p for p in positions if p["code"] == code]
    assert len(got) == 1, f"{code} 应恰有1条, 实得 {len(got)}"
    return got[0]


def main():
    # ---------- 1. 清仓重开 = 新周期，全重置 ----------
    ledger = tx([
        ["2026-01-05", "600001", "甲股", "买入", "形态甲", 10.0, 100, 100, 9.0, None],
        ["2026-01-20", "600001", "甲股", "卖出", "", 11.0, 100, 0, None, 100.0],
        ["2026-02-02", "600001", "甲股", "买入", "形态乙", 20.0, 50, 50, None, None],
    ])
    p = one(B.aggregate_subjective_positions(ledger, "2026-02-03"))
    check("重开周期成本只算新周期买入", p["cost"] == 20.0, f"cost={p['cost']}")
    check("重开周期买入日重置", p["buy_dates"] == ["2026-02-02"]
          and p["cycle_start"] == "2026-02-02" and p["first_date"] == "2026-02-02")
    check("重开周期止损不继承旧周期", p["stop"] is None)
    check("重开周期形态状态取新买入行", p["form"] == "形态乙")
    check("重开周期已实现不带旧周期", p["realized"] == 0.0
          and p["realized_total"] == 100.0)
    check("重开周期交易列表只含本周期", p["txns"] == ["2026-02-02买入50股@20.00"],
          str(p["txns"]))
    check("周期计数", p["cycle_no"] == 2 and p["closed_cycles"] == 1
          and p["remaining"] == 50)
    check("旧周期存档成本/已实现", len(p["past_cycles"]) == 1
          and p["past_cycles"][0]["cost"] == 10.0
          and p["past_cycles"][0]["realized"] == 100.0)
    check("账本总笔数跨周期累计", p["n_buy"] == 2 and p["n_sell"] == 1)

    # 同一账本在清仓时点看：已清仓、成本仍是旧周期
    p_flat = one(B.aggregate_subjective_positions(ledger, "2026-01-20"))
    check("清仓时点为已清仓周期", p_flat["remaining"] == 0
          and p_flat["cost"] == 10.0 and p_flat["closed_cycles"] == 1
          and p_flat["cycle_no"] == 1)
    # 清仓前时点看：仍持仓
    p_open = one(B.aggregate_subjective_positions(ledger, "2026-01-19"))
    check("清仓前时点仍持仓", p_open["remaining"] == 100
          and p_open["closed_cycles"] == 0 and p_open["stop"] == 9.0)

    # ---------- 周期内加仓/减仓：成本加权、减仓不改成本 ----------
    ledger2 = tx([
        ["2026-03-02", "600001", "甲股", "买入", "形态甲", 10.0, 100, 100, 9.0, None],
        ["2026-03-03", "600001", "甲股", "买入", "", 12.0, 100, 200, None, None],
        ["2026-03-04", "600001", "甲股", "减仓", "", 13.0, 50, 150, 9.5, 100.0],
    ])
    p2 = one(B.aggregate_subjective_positions(ledger2, "2026-03-04"))
    check("周期内加权成本", p2["cost"] == 11.0 and p2["remaining"] == 150)
    check("周期内买入日全保留(首买锚点)", p2["buy_dates"] == ["2026-03-02", "2026-03-03"])
    check("周期内止损可更新", p2["stop"] == 9.5 and p2["cycle_no"] == 1)
    check("周期内已实现计入本周期", p2["realized"] == 100.0)

    # ---------- 2. 报告日之后交易过滤（当天含） ----------
    ledger3 = tx([
        ["2026-04-01", "600001", "甲股", "买入", "", 10.0, 100, 100, 9.0, None],
        ["2026-04-10", "600001", "甲股", "减仓", "", 11.0, 40, 60, None, 40.0],
        ["2026-04-10", "000002", "乙股", "买入", "", 5.0, 200, 200, 4.5, None],
    ])
    hist = B.aggregate_subjective_positions(ledger3, "2026-04-09")
    check("历史报告不见未来减仓", one(hist)["remaining"] == 100
          and one(hist)["n_sell"] == 0 and one(hist)["realized"] == 0.0)
    check("历史报告不见未来新股", [q["code"] for q in hist] == ["600001"])
    same_day = B.aggregate_subjective_positions(ledger3, "2026-04-10")
    check("报告日当天交易计入", one(same_day)["remaining"] == 60
          and one(same_day, "000002")["remaining"] == 200)
    check("全部交易在报告日之后则为空",
          B.aggregate_subjective_positions(ledger3, "2026-03-31") == [])
    check("空账本为空", B.aggregate_subjective_positions(tx([]), "2026-04-10") == [])
    check("账本文件不存在为空",
          B.load_subjective_positions("/nonexistent/subjective_trades.csv",
                                      "2026-04-10") == [])
    # 输入 DataFrame 不被改动
    before_cols = list(ledger3.columns)
    B.aggregate_subjective_positions(ledger3, "2026-04-10")
    check("聚合不改动输入账本", list(ledger3.columns) == before_cols)

    # ---------- 无剩余股数列：股数加减定清仓/重开 ----------
    ledger4 = tx([
        ["2026-05-06", "600001", "甲股", "买入", "", 10.0, 100, None, None, None],
        ["2026-05-07", "600001", "甲股", "卖出", "", 9.0, 100, None, None, -100.0],
        ["2026-05-08", "600001", "甲股", "买入", "", 5.0, 10, None, None, None],
    ], with_remaining=False)
    p4 = one(B.aggregate_subjective_positions(ledger4, "2026-05-08"))
    check("无剩余列也能分周期", p4["cycle_no"] == 2 and p4["cost"] == 5.0
          and p4["remaining"] == 10 and p4["realized"] == 0.0)
    # 同日先卖后买 = 新周期；同日先买后卖 = 同周期清仓
    ledger5 = tx([
        ["2026-05-06", "600001", "甲股", "买入", "", 10.0, 100, 100, None, None],
        ["2026-05-07", "600001", "甲股", "卖出", "", 11.0, 100, 0, None, 100.0],
        ["2026-05-07", "600001", "甲股", "买入", "", 12.0, 30, 30, None, None],
    ])
    p5 = one(B.aggregate_subjective_positions(ledger5, "2026-05-07"))
    check("同日卖清再买为新周期", p5["cycle_no"] == 2 and p5["cost"] == 12.0)
    # 孤儿卖出后买入：新周期成本只算买入，不崩
    ledger6 = tx([
        ["2026-06-01", "600001", "甲股", "卖出", "", 11.0, 100, 0, None, 100.0],
        ["2026-06-02", "600001", "甲股", "买入", "", 8.0, 40, 40, None, None],
    ])
    p6 = one(B.aggregate_subjective_positions(ledger6, "2026-06-02"))
    check("孤儿卖出后买入开新周期", p6["cycle_no"] == 2 and p6["cost"] == 8.0
          and p6["remaining"] == 40 and p6["n_sell"] == 1)

    # ---------- 持仓天数：买入日第0日，重开重置 ----------
    bars = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07",
                           "2026-02-02", "2026-02-03", "2026-02-04"])
    check("持仓天数买入日记第0日",
          B.holding_trading_days(bars, "2026-01-05", "2026-01-07") == 2)
    check("持仓天数报告日之后不计",
          B.holding_trading_days(bars, "2026-01-05", "2026-01-06") == 1)
    check("重开周期持仓天数重置",
          B.holding_trading_days(bars, "2026-02-02", "2026-02-04") == 2
          and B.holding_trading_days(bars, "2026-01-05", "2026-02-04") == 5)

    # ---------- 3. 口径标注文案 ----------
    v, t = B.VCP_CALIBER_NOTE, B.TRAILING_CALIBER_NOTE
    check("VCP标注:结构位vs固定7.5%不互用",
          "不互用" in v and "结构" in v and "固定7.5%" in v and "0.925" in v)
    check("移动线标注:盘中最高价vs最高收盘价不互用",
          "不互用" in t and "盘中最高价" in t and "最高收盘价" in t)
    check("两条标注互不串话", "盘中最高价" not in v and "7.5%" not in t)

    # ---------- 真实历史报告回归（数据缺失则跳过并明说） ----------
    daily = os.path.join(B.BASE, "daily")
    for date, must, must_not in [
        # 12-18: 兰生/TCL 均在报告日之后买入，主观段应为空
        ("2026-12-18", ["无已告知的主观持仓"], ["兰生股份", "TCL智家", "2026-12-22减仓"]),
        # 12-21: 兰生余2100股成本9.12；12-22 减仓与 TCL 不得出现
        ("2026-12-21", ["兰生股份", "现余2100股", "本周期成本9.12", "已持仓0个交易日"],
         ["TCL智家", "2026-12-22减仓", "现余1000股"]),
    ]:
        if not os.path.exists(os.path.join(daily, date, "scan_result.json")):
            print(f"skip 历史报告回归 {date}（scan_result.json 缺失）")
            continue
        out = tempfile.mkdtemp(prefix=f"br_test_{date}_")
        r = subprocess.run([sys.executable,
                            os.path.join(daily, "build_report.py"), date, out],
                           capture_output=True, text=True)
        assert r.returncode == 0, f"build_report {date} 失败:\n{r.stderr[-2000:]}"
        md = open(os.path.join(out, "report.md"), encoding="utf-8").read()
        subj = md.split("## 主观持仓状态")[1].split("## 出场参考")[0]
        check(f"{date} 主观段应含", all(s in subj for s in must),
              str([s for s in must if s not in subj]))
        check(f"{date} 主观段不含未来交易", all(s not in subj for s in must_not),
              str([s for s in must_not if s in subj]))
        check(f"{date} 报告含两条口径标注",
              B.VCP_CALIBER_NOTE in md and B.TRAILING_CALIBER_NOTE in md)
        check(f"{date} VCP表头为结构位", "收缩低点（结构位）" in md
              and "收缩低点止损" not in md)

    print(f"\n全部 {len(PASS)} 项通过")


if __name__ == "__main__":
    main()
