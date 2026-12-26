#!/usr/bin/env python3
"""平台突破后站稳跟随 v2: 买点后20日空间 (不看止损).
Candidate = platform_forming_5pct_candidate_trades.csv (9,830, frozen v2, next-open entry).
Random control: for each candidate, same stock + same entry year, uniform random eligible
entry day (open, exclude limit-up open >=9.5%, exclude +-20d around candidate entry).
Gross returns, no stop, no fees. Seed fixed.
"""
import os, sys, json
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "daily"))
import local_data as LD
BASE = os.path.dirname(os.path.abspath(__file__))

BY = None
def init(by):
    global BY
    BY = by

def work(sym):
    df = LD.load_qfq_df(sym, min_bars=200)
    if df is None:
        return []
    o, h, l, c = (df[k].values.astype(float) for k in ["open", "high", "low", "close"])
    years = pd.DatetimeIndex(df.date.values).year.values
    n = len(df)
    gap = np.empty(n); gap[0] = 0; gap[1:] = o[1:] / c[:-1] - 1
    elig = (np.arange(n) + 19 < n) & (o > 0) & (gap < 0.095)
    rng = np.random.default_rng(abs(hash(sym)) % (2**32))
    out = []
    for r in BY[sym]:
        e = int(r["d"]) + 1
        if e + 19 >= n or o[e] <= 0:
            continue
        pool = np.where(elig & (years == int(r["entry_year"])) &
                        (np.abs(np.arange(n) - e) > 20))[0]
        if len(pool) == 0:
            continue
        re_ = int(rng.choice(pool))
        out.append(dict(
            sym=sym, entry_date=str(r["entry_date"]), year=int(r["entry_year"]),
            breadth60=float(r["breadth60"]) if pd.notna(r["breadth60"]) else np.nan,
            mfe20_csv=float(r["mfe20"]), fwd20_csv=float(r["fwd20"]),
            P=c[e:e+20] / o[e] - 1, H=h[e:e+20] / o[e] - 1, L=l[e:e+20] / o[e] - 1,
            RP=c[re_:re_+20] / o[re_] - 1, RH=h[re_:re_+20] / o[re_] - 1,
            RL=l[re_:re_+20] / o[re_] - 1))
    return out

if __name__ == "__main__":
    cand = pd.read_csv(os.path.join(BASE, "platform_forming_5pct_candidate_trades.csv"),
                       parse_dates=["date", "entry_date"], low_memory=False)
    cand["entry_year"] = cand.entry_date.dt.year
    by = {}
    for s, g in cand.groupby("sym"):
        by[s] = g[["d", "entry_date", "entry_year", "breadth60", "mfe20", "fwd20"]].to_dict("records")
    print("cand", len(cand), "syms", len(by), flush=True)
    with Pool(8, initializer=init, initargs=(by,)) as pool:
        res = [x for out in pool.imap_unordered(work, list(by), chunksize=20) for x in out]
    P = np.array([r["P"] for r in res]); H = np.array([r["H"] for r in res])
    L = np.array([r["L"] for r in res])
    RP = np.array([r["RP"] for r in res]); RH = np.array([r["RH"] for r in res])
    RL = np.array([r["RL"] for r in res])
    M = pd.DataFrame([{k: r[k] for k in ["sym", "entry_date", "year", "breadth60",
                                         "mfe20_csv", "fwd20_csv"]} for r in res])
    print("paths", P.shape, RP.shape)
    print("check mfe maxdiff", np.abs(H.max(1) - M.mfe20_csv).max(),
          "fwd20 maxdiff", np.abs(P[:, -1] - M.fwd20_csv).max())
    np.savez_compressed(os.path.join(BASE, "platform_forward20_paths.npz"),
                        P=P, H=H, L=L, RP=RP, RH=RH, RL=RL)
    M.to_csv(os.path.join(BASE, "platform_forward20_meta.csv"), index=False)

    def summ(Px, Hx, Lx, label):
        mfe, mae, fwd = Hx.max(1), Lx.min(1), Px[:, -1]
        d = dict(label=label, n=len(Px), mfe_mean=mfe.mean(), mfe_med=np.median(mfe),
                 mfe_p25=np.quantile(mfe, .25), mfe_p75=np.quantile(mfe, .75),
                 mfe_p90=np.quantile(mfe, .90), mfe_p95=np.quantile(mfe, .95),
                 p_mfe5=(mfe >= .05).mean(), p_mfe10=(mfe >= .10).mean(),
                 p_mfe15=(mfe >= .15).mean(), p_mfe20=(mfe >= .20).mean(),
                 p_mfe30=(mfe >= .30).mean(), fwd_mean=fwd.mean(), fwd_med=np.median(fwd),
                 fwd_p10=np.quantile(fwd, .10), fwd_p25=np.quantile(fwd, .25),
                 fwd_p75=np.quantile(fwd, .75), fwd_p90=np.quantile(fwd, .90),
                 p_fwd_pos=(fwd > 0).mean(), p_fwd10=(fwd >= .10).mean(),
                 mae_med=np.median(mae), mae_p10=np.quantile(mae, .10),
                 peak_day_med=np.median(Hx.argmax(1) + 1),
                 mfe5_med=np.median(Hx[:, :5].max(1)), mfe10_med=np.median(Hx[:, :10].max(1)),
                 mfe5_mean=Hx[:, :5].max(1).mean(), mfe10_mean=Hx[:, :10].max(1).mean())
        print(f"{label:22s} n={d['n']:6d} MFE med {d['mfe_med']*100:5.1f}% mean {d['mfe_mean']*100:5.1f}% "
              f"p75 {d['mfe_p75']*100:5.1f}% p90 {d['mfe_p90']*100:5.1f}% | P>=10% {d['p_mfe10']*100:4.1f}% "
              f">=20% {d['p_mfe20']*100:4.1f}% | fwd20 mean {d['fwd_mean']*100:+5.2f}% med {d['fwd_med']*100:+5.2f}% "
              f"win {d['p_fwd_pos']*100:4.1f}% | MAE med {d['mae_med']*100:5.1f}% peakday {d['peak_day_med']:.0f}")
        return d

    rows = [summ(P, H, L, "形态全期"), summ(RP, RH, RL, "随机对照同股同年")]
    for label, mask in [("形态 2017后", M.year >= 2017),
                        ("形态 A级 breadth>0.6", M.breadth60 > 0.6),
                        ("形态 B级 0.5-0.6", M.breadth60.between(0.5, 0.6)),
                        ("形态 C级 breadth<0.5", M.breadth60 < 0.5)]:
        m = mask.values
        rows.append(summ(P[m], H[m], L[m], label))
        if "2017" in label:
            rows.append(summ(RP[m], RH[m], RL[m], "随机 2017后"))
    pd.DataFrame(rows).to_csv(os.path.join(BASE, "platform_forward20_stats.csv"), index=False)
    curve = pd.DataFrame(dict(
        day=np.arange(1, 21), cand_mean=P.mean(0), cand_med=np.median(P, 0),
        cand_p10=np.quantile(P, .10, axis=0), cand_p25=np.quantile(P, .25, axis=0),
        cand_p75=np.quantile(P, .75, axis=0), cand_p90=np.quantile(P, .90, axis=0),
        rand_mean=RP.mean(0), rand_med=np.median(RP, 0),
        cand_mfe_med=np.median(np.maximum.accumulate(H, 1), 0),
        cand_mfe_mean=np.maximum.accumulate(H, 1).mean(0),
        rand_mfe_med=np.median(np.maximum.accumulate(RH, 1), 0),
        rand_mfe_mean=np.maximum.accumulate(RH, 1).mean(0)))
    curve.to_csv(os.path.join(BASE, "platform_forward20_curve.csv"), index=False)
    print(curve.iloc[[0, 4, 9, 19]].round(4).to_string(index=False))
