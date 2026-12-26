#!/usr/bin/env python3
"""口径二 09:25 集合竞价开盘实价现算股数 CLI（拒绝照昨收直接下单）。

用法：
  1. 现算 ETF 核心仓买卖股数（读取最新 k2_order_<cut>.json 目标权重与资金）：
     python -X utf8 -B systematic_k2/calc_open_lots.py --px500 6.42 --px1000 2.45 --held500 0 --held1000 0
  2. 同时现算某只 Engine 2 个股开仓股数：
     python -X utf8 -B systematic_k2/calc_open_lots.py --px500 6.42 --px1000 2.45 --stock sh600001:10.60:10.00
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import k2_engine as K2  # noqa: E402


def latest_order_json(reports_dir: Path = K2.REPORTS_DIR) -> Path:
    cands = sorted(reports_dir.glob("k2_order_*.json"))
    if not cands:
        raise FileNotFoundError(f"未找到执行单 JSON: {reports_dir}")
    return cands[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description="口径二 09:25 开盘实价现算买卖整手工具")
    ap.add_argument("--order-json", default=None, help="指定 k2_order_<cut>.json（默认取最新）")
    ap.add_argument("--px500", type=float, required=True, help="510500 实际开盘价")
    ap.add_argument("--px1000", type=float, required=True, help="512100 实际开盘价")
    ap.add_argument("--held500", type=int, default=0, help="当前已持有 510500 股数")
    ap.add_argument("--held1000", type=int, default=0, help="当前已持有 512100 股数")
    ap.add_argument("--stock", action="append", default=[], help="个股现算: sym:开盘价:止损价（可重复）")
    args = ap.parse_args()

    jp = Path(args.order_json) if args.order_json else latest_order_json()
    obj = json.loads(jp.read_text(encoding="utf8"))
    cut = obj["cut"]
    etf_cap = float(obj["etf_capital"])
    stk_cap = float(obj["stock_capital"])
    w_core = float(obj["macro"]["w_core"])

    orders = K2.compute_etf_orders(
        etf_cap, w_core,
        {"sh510500": args.px500, "sh512100": args.px1000},
        held_shares={"sh510500": args.held500, "sh512100": args.held1000},
    )
    print("=" * 78)
    print(f"[09:25 开盘实价现算] 信号日={cut} | v1.0 目标仓位={w_core*100:.1f}% | ETF资金=¥{etf_cap:,.0f}")
    for o in orders:
        delta = int(o["est_delta_shares"] or 0)
        act = "买入" if delta > 0 else ("卖出" if delta < 0 else "不动")
        print(
            f"  {o['code']} {o['name']} @ 实价 {o['ref_close']:.3f} | 目标金额 ¥{o['target_amt']:,.0f} "
            f"-> 目标 {o['target_shares']:,} 股 | 现持 {o['est_prev_shares']:,} 股 -> 【{act} {abs(delta):,} 股】"
        )
    for item in args.stock:
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"--stock 格式应为 sym:开盘价:止损价，收到: {item}")
        sym, opx, spx = parts[0], float(parts[1]), float(parts[2])
        res = K2.compute_stock_open_lots(stk_cap, sym, opx, spx)
        print(f"  个股 {K2.normalize_sym(sym)} @ 开盘 {opx:.2f} / 止损 {spx:.2f} -> 【{res['action']}】 {res['shares']:,} 股 (¥{res['est_amt']:,.0f}) | {res['reason']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
