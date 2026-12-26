#!/usr/bin/env python3
"""Daily pre-market scan, signal-reference caliber, definitions identical
to backtest (see signals.py). Usage: daily_scan.py [--date YYYY-MM-DD]
[--no-update]. Incremental update refetches qfq factors + latest raw bars
and recomputes adjusted history from raw — never splices raw onto qfq.
Streaming/low-memory: workers return signals + market aggregates only."""
import os, glob, json, sys, argparse
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import signals as S
from pathlib import Path

RUN = os.environ.get("PULLBACK_RUN")

def load_cut(path, cut, min_bars):
    if RUN:
        df = pd.read_parquet(path)
        if len(df) < min_bars:
            return None
        if df.date.iloc[-1] != cut:
            raise ValueError(f"wrong trading day: {path}")
        return df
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
    sym = Path(path).stem
    df = load_cut(path, cut, 200)
    if df is None:
        return sym, [], {}, [], None, None
    cand = S.platform_candidates(df, sym)
    agg = S.market_agg(df)
    vcp = []
    df300 = (df if len(df) >= 300 else None) if RUN else load_cut(path, cut, 300)
    if df300 is not None:
        vcp = S.vcp_scan(df300, sym)
    return sym, cand, agg, vcp, str(df.date.iloc[-1].date()), float(df.close.iloc[-1])

MIDX = None; CONFIRMED = None; CUT = None
def init(midx, confirmed, cut):
    global MIDX, CONFIRMED, CUT
    MIDX, CONFIRMED, CUT = midx, confirmed, cut

def work2(args):
    """Trough scan + platform forming + RS overview, per stock reload."""
    path = args
    sym = Path(path).stem
    df = load_cut(path, CUT, 200)
    if df is None:
        return [], None, None, None
    sigs, tform = S.trough_scan(df, sym, MIDX)
    pform = None
    if df.date.iloc[-1] == CUT:
        pform = S.platform_forming(df, sym, CONFIRMED.get(sym, set()))
    rs_val = None
    if df.date.iloc[-1] == CUT and len(df) >= 130:
        midx_arr = np.array([MIDX.get(d, np.nan) for d in df.date])
        rs = df.close.values / midx_arr
        if np.isfinite(rs[-61:]).all():
            rs_val = float(rs[-1] / np.nanmax(rs[-61:-1]) - 1)
    return sigs, tform, pform, rs_val

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--no-update", action="store_true")
    args = ap.parse_args()
    files = [f for f in sorted(glob.glob(os.path.join(S.DATA, "*.pkl")))
             if not os.path.basename(f).startswith("_")]
    syms = [os.path.basename(f)[:-4] for f in files]
    upd = {"updated": 0, "same": 0, "fail": []}
    if RUN:
        if not args.no_update or not args.date:
            ap.error("Local inputs require --date and --no-update")
        meta = json.loads((Path(RUN) / "input.json").read_text(encoding="utf8"))
        syms = sorted(meta["names"])
        files = [Path(os.environ["PULLBACK_BARS"]) / (sym + ".parquet") for sym in syms]
        upd["fail"] = meta["fail"]
    if not files:
        ap.error("没有行情。请使用 run_all_after_close.cmd")
    if not args.no_update:
        res, fail = S.update_universe(syms)
        upd["updated"] = sum(1 for v in res.values() if v[0] == "updated")
        upd["same"] = sum(1 for v in res.values() if v[0] == "same")
        upd["fail"] = fail
        print("update:", upd["updated"], "updated,", upd["same"], "same,",
              len(fail), "fail", flush=True)
    if args.date:
        cut = pd.Timestamp(args.date)
    else:
        lasts = []
        for f in files[::97]:
            raw, _ = S.load_raw(f)
            if raw:
                lasts.append(raw[-1]["day"])
        cut = pd.Timestamp(max(lasts))
    out_dir = RUN or os.path.join(S.BASE, "daily", str(cut.date()))
    os.makedirs(out_dir, exist_ok=True)
    cand_rows, vcp_all, agg = [], [], {}
    last_date, last_close = {}, {}
    with Pool(4) as p:
        for sym, cand, a, v, ld, lc in p.imap_unordered(
                work, [(f, cut) for f in files], chunksize=32):
            cand_rows += cand; vcp_all += v; S.merge_agg(agg, a)
            if ld:
                last_date[sym] = ld; last_close[sym] = lc
    mkt = S.build_market_from_agg(agg)
    mkt = mkt[(mkt.date <= cut) & (mkt.cnt >= 500)].reset_index(drop=True)
    if len(mkt) < 251 or mkt.date.iloc[-1] != cut:
        raise RuntimeError("市场日线不足或截止日不匹配")
    midx = mkt.set_index("date").idx
    cand = pd.DataFrame(cand_rows)
    bal = S.platform_balanced(cand) if len(cand) else cand
    confirmed = {}
    if len(bal):
        for sym, g in bal.groupby("sym"):
            confirmed[sym] = set(g.t0.astype(int))
    trough_all, trough_form, forming, rs_vals = [], [], [], []
    with Pool(4, initializer=init, initargs=(midx, confirmed, cut)) as p:
        for sigs, tform, pform, rs_val in p.imap_unordered(work2, files, chunksize=32):
            trough_all += sigs
            if tform:
                trough_form.append(tform)
            if pform:
                forming.append(pform)
            if rs_val is not None:
                rs_vals.append(rs_val)
    names = meta["names"] if RUN else S.stock_names()
    recent_start = mkt.date.iloc[-15] if len(mkt) >= 15 else mkt.date.iloc[0]
    def recent(rows):
        return [r for r in rows if pd.Timestamp(r["date"]) >= recent_start]
    bal_recent = bal[bal.date >= recent_start] if len(bal) else bal
    forming.sort(key=lambda x: (x["n_miss"], abs(x["width_now"] - .045)))
    trough_form.sort(key=lambda x: -x["gap_ma20"])
    last = mkt.iloc[-1]
    rs_vals = np.array(rs_vals)
    cover = dict(pool=meta["pool"] if RUN else len(syms), loaded=len(last_date),
                 to_cut=int(sum(1 for d in last_date.values() if d == str(cut.date()))),
                 stale=[[s, d] for s, d in last_date.items() if d != str(cut.date())][:20],
                 update=upd)
    def clean(rows):
        out = []
        for r in rows:
            r = dict(r); r["name"] = names.get(r["sym"], "")
            for k, v in list(r.items()):
                if isinstance(v, pd.Timestamp):
                    r[k] = str(v.date())
                elif isinstance(v, (np.floating, np.integer, np.bool_)):
                    r[k] = v.item()
            out.append(r)
        return out
    trough_recent = clean(sorted(recent(trough_all), key=lambda x: x["date"]))
    for r in trough_recent:
        r["close_now"] = last_close.get(r["sym"])
    # market state from CSI All Share (000985); equal-weight index kept
    # only as RS denominator / internal. Thresholds were calibrated on
    # the equal-weight index — report both states when they differ.
    eq_state = S.market_state(last)
    idx_info = dict(source="equal_weight_fallback", state_eq=eq_state)
    state = eq_state
    try:
        csi = S.fetch_csi_all(None if RUN else os.path.join(S.BASE, "daily", "csi000985.csv"))
        csi = csi[csi.date <= cut].reset_index(drop=True)
        cl = csi.iloc[-1]
        if cl.date != cut or not np.isfinite(cl.dd250):
            raise ValueError("中证全指过期或历史不足")
        csi_state = ("熊末深跌" if cl.dd250 < -0.20 else
                     "强势" if (cl.close > cl.ma60 and cl.dd250 > -0.10
                                and last.breadth60 > 0.5) else "震荡")
        state = csi_state
        idx_info = dict(source="csi000985_tencent", state_eq=eq_state,
                        close=float(cl.close), dd250=float(cl.dd250),
                        ret=float(cl.ret), above_ma20=bool(cl.close > cl.ma20),
                        above_ma60=bool(cl.close > cl.ma60),
                        date=str(cl.date.date()))
        csi.to_csv(os.path.join(out_dir, "index_csi000985.csv"), index=False)
    except Exception as e:
        idx_info["error"] = str(e)[:200]
    res = dict(cut=str(cut.date()), recent_start=str(recent_start.date()),
               state=state, index=idx_info, cover=cover,
               mkt=dict(date=str(last.date.date()), ret=float(last.ret),
                        dd250=float(last.dd250), breadth60=float(last.breadth60),
                        adv=float(last.adv), above_ma20=bool(last.idx > last.ma20),
                        above_ma60=bool(last.idx > last.ma60), cnt=int(last.cnt)),
               rs=dict(n=len(rs_vals),
                       share_gt_m15=float((rs_vals > -0.15).mean()) if len(rs_vals) else None,
                       share_gt_m05=float((rs_vals > -0.05).mean()) if len(rs_vals) else None),
               platform_sig=clean(bal_recent.to_dict("records")) if len(bal_recent) else [],
               platform_last=clean(bal.sort_values("date").tail(1).to_dict("records")) if len(bal) else [],
               platform_forming=clean(forming), platform_forming_n=len(forming),
               trough_sig=trough_recent,
               trough_form=clean(trough_form[:15]), trough_form_n=len(trough_form),
               vcp_sig=clean(sorted(recent(vcp_all), key=lambda x: x["date"])))
    mkt.to_csv(os.path.join(out_dir, "market.csv"), index=False)
    json.dump(res, open(os.path.join(out_dir, "scan_result.json"), "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ["cut", "state", "mkt"]},
                     ensure_ascii=False, indent=1))
    print("cover", cover["pool"], cover["loaded"], cover["to_cut"],
          "| platform recent", len(res["platform_sig"]), "forming", len(forming),
          "| trough recent", len(trough_recent), "forming", len(trough_form),
          "| vcp recent", len(res["vcp_sig"]))
    print("out", out_dir)

if __name__ == "__main__":
    main()
