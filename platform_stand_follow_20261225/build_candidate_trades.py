#!/usr/bin/env python3
"""Build platform_forming_5pct_candidate_trades.csv from panel outcomes (frozen v2).

Frozen v2 rules (platform_morphology_definition.md / platform_forming_5pct.md):
  - anchor: box60<=0.30, ret60_pre<=0.20, nlim20<2
  - age in [5, 9], width in [0.04, 0.06), closes_below_before==0, ~already_conf
  - first trigger per anchor (sym, t0)
  - execution guard: entry_width in [0.02, 0.09], ~entry_limitup, ~entry_below_pivot
  - per-stock 20 trading-day dedup (d - last_d > 20)
"""
import os
import numpy as np
import pandas as pd

import local_data as LD

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    x = pd.read_csv(
        os.path.join(BASE, "platform_forming_panel_outcomes.csv.gz"),
        parse_dates=["date", "t0_date", "entry_date"],
        low_memory=False,
    )
    x = x.rename(columns={
        "ret60_x": "ret60_pre",
        "ret5_x": "ret5_pre",
        "ret20_x": "ret20_pre",
        "ret5_y": "fwd5",
        "ret10_y": "fwd10",
        "ret20_y": "fwd20",
        "ret60_y": "fwd60",
    })
    x = x[~x["already_conf"].fillna(False)].copy()
    for c in ["r_a60", "r_b20", "r_c60", "r_d20"]:
        x[c + "_net"] = x[c] - 0.003 / x["entry_width"]
        x[c + "_net10"] = x[c] - 0.001 / x["entry_width"]
    x["year"] = x["date"].dt.year

    # Market forward 20d return over same holding window (entry_date open ~ trigger close idx -> +19d close idx)
    mkt = pd.read_csv(LD.latest_market_csv(), parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    mkt["mkt_fwd20"] = mkt["idx"].shift(-20) / mkt["idx"] - 1.0
    x = x.merge(mkt[["date", "mkt_fwd20"]], on="date", how="left")
    x["excess20"] = x["fwd20"] - x["mkt_fwd20"]

    mask = (
        (x["box60"] <= 0.30)
        & (x["ret60_pre"] <= 0.20)
        & (x["nlim20"] < 2)
        & x["age"].between(5, 9)
        & x["width"].between(0.04, 0.06, inclusive="left")
        & (x["closes_below_before"] == 0)
    )
    q = x[mask].sort_values(["sym", "t0", "d"]).drop_duplicates(["sym", "t0"], keep="first")
    q = q[
        q["entry_width"].between(0.02, 0.09)
        & ~q["entry_limitup"].fillna(False)
        & ~q["entry_below_pivot"].fillna(False)
    ].copy()

    # Check both 20-trading-day spacing definitions and apply per-stock dedup (>20 bars).
    q = q.sort_values(["sym", "d"]).reset_index(drop=True)
    keep = []
    last_sym, last_d = None, -10**9
    for sym, d in zip(q["sym"].values, q["d"].values):
        if sym != last_sym or (int(d) - last_d) > 20:
            keep.append(True)
            last_sym, last_d = sym, int(d)
        else:
            keep.append(False)
    q = q[np.array(keep)].reset_index(drop=True)

    out = os.path.join(BASE, "platform_forming_5pct_candidate_trades.csv")
    q.to_csv(out, index=False, encoding="utf8")
    n20 = int(q["fwd20"].notna().sum())
    print(f"wrote {out}: rows={len(q)}, dates={q['date'].nunique()}, with_entry={q['entry_date'].notna().sum()}, fwd20_notna={n20}")
    print(f"2017+: {(q['year'] >= 2017).sum()}, fwd20_pos={(q['fwd20'] > 0).mean():.4f}, mfe10={(q['mfe20'] >= 0.10).mean():.4f}, r_b20_net={q['r_b20_net'].mean():+.4f}")


if __name__ == "__main__":
    main()
