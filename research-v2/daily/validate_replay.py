#!/usr/bin/env python3
"""Replay validation: truncate data at month-end, run daily signal library,
compare signals in that month vs backtest signal sets, trade by trade.
Months: 2025-07 (platform 12 + VCP 12), 2024-02 (trough 64 + platform 1).
No month has all three (environment separation). Streaming, low memory."""
import os, glob, sys
import pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signals as S

BASE = S.BASE
MONTHS = [("2025-07-31", "2025-07"), ("2024-02-29", "2024-02")]

def load_cut(path, cut, min_bars):
    raw, fac = S.load_raw(path)
    if raw is None:
        return None
    df = S.qfq_df(raw, fac, min_bars)
    if df is None:
        return None
    # eligibility by FULL history length (backtest pool), then truncate:
    # young stocks still contribute to market index before 200 bars
    df = df[df.date <= cut].reset_index(drop=True)
    return df if len(df) else None

def work(args):
    path, cut = args
    sym = os.path.basename(path)[:-4]
    df = load_cut(path, cut, 200)
    if df is None:
        return sym, [], {}, []
    cand = S.platform_candidates(df, sym)
    agg = S.market_agg(df)
    vcp = []
    df300 = load_cut(path, cut, 300)
    if df300 is not None:
        vcp = S.vcp_scan(df300, sym)
    return sym, cand, agg, vcp

MIDX = None
def init(midx):
    global MIDX; MIDX = midx

def trough_work(args):
    path, cut = args
    sym = os.path.basename(path)[:-4]
    df = load_cut(path, cut, 200)
    if df is None:
        return []
    sigs, _ = S.trough_scan(df, sym, MIDX)
    return sigs

def main():
    files = [f for f in sorted(glob.glob(os.path.join(S.DATA, "*.pkl")))
             if not os.path.basename(f).startswith("_")]
    bt_p = pd.read_csv(os.path.join(BASE, "score_balanced.csv"), parse_dates=["date"])
    bt_t = pd.read_csv(os.path.join(BASE, "trough2_final_signals.csv"), parse_dates=["date"])
    bt_v = pd.read_csv(os.path.join(BASE, "vcp_trades.csv"), parse_dates=["date"])
    bt_v = bt_v[bt_v.group == "strict_fixed"]
    all_ok = True
    for cut_s, ym in MONTHS:
        cut = pd.Timestamp(cut_s); lo = pd.Timestamp(ym + "-01")
        cand_rows, vcp, agg = [], [], {}
        with Pool(4) as p:
            for sym, cand, a, v in p.imap_unordered(work, [(f, cut) for f in files], chunksize=32):
                cand_rows += cand; vcp += v; S.merge_agg(agg, a)
        mkt = S.build_market_from_agg(agg)
        midx = mkt.set_index("date").idx
        trough = []
        with Pool(4, initializer=init, initargs=(midx,)) as p:
            for sigs in p.imap_unordered(trough_work, [(f, cut) for f in files], chunksize=32):
                trough += sigs
        cand = pd.DataFrame(cand_rows)
        bal = S.platform_balanced(cand) if len(cand) else cand
        def in_month(dates):
            return (dates >= lo) & (dates <= cut)
        got_p = bal[in_month(bal.date)] if len(bal) else bal
        exp_p = bt_p[in_month(bt_p.date)]
        got_t = [r for r in trough if lo <= r["date"] <= cut]
        exp_t = bt_t[in_month(bt_t.date)]
        got_v = [r for r in vcp if lo <= r["date"] <= cut]
        exp_v = bt_v[in_month(bt_v.date)]
        def keyset(rows):
            return set((r["sym"], str(pd.Timestamp(r["date"]).date())) for r in rows)
        checks = [("platform", keyset(got_p.to_dict("records")), keyset(exp_p.to_dict("records"))),
                  ("trough", keyset(got_t), keyset(exp_t.to_dict("records"))),
                  ("vcp", keyset(got_v), keyset(exp_v.to_dict("records")))]
        print(f"\n=== replay {ym} (cut {cut.date()}) ===", flush=True)
        for name, got, exp in checks:
            ok = got == exp; all_ok &= ok
            print(f"{name}: got {len(got)} expected {len(exp)} match={ok}", flush=True)
            if not ok:
                print("  extra:", sorted(got - exp)[:10])
                print("  missing:", sorted(exp - got)[:10])
        if len(got_p) and len(exp_p):
            m = got_p.merge(exp_p, on=["sym", "date"], suffixes=("_got", "_exp"))
            print(f"platform width max|diff|={abs(m.width_got-m.width_exp).max():.2e} "
                  f"t0 match={bool((m.t0_got==m.t0_exp).all())} t1 match={bool((m.t1_got==m.t1_exp).all())}")
    print("\nALL MATCH" if all_ok else "\nMISMATCH FOUND")
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
