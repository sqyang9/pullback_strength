#!/usr/bin/env python3
"""平台站稳 v2 + 窄止损分档: 先摸大空间还是先止损?
Paths from platform_forward20_paths.npz (entry open = 0, 20d OHLC relative).
Rules: A-share T+1 -> exits only from day2 (idx1). Same-day target+stop both
touched = stop first (conservative; optimistic bound also reported).
Exit for expectancy: target +T / stop -s / day20 close, fee 0.30% round trip,
stop fills at stop price (gap-down slippage NOT counted -> optimistic).
R = (ret - fee) / s.
Washout = stopped, then later (after stop day) high >= +20% within 20d.
"""
import os
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(BASE, "platform_forward20_paths.npz"))
meta = pd.read_csv(os.path.join(BASE, "platform_forward20_meta.csv"))
FEE = 0.003
STOPS = [0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]

def first_passage(P, H, L, s, tgt, stop_first=True):
    """Return outcome array: 1 target, -1 stop, 0 expiry; exit ret; exit day idx."""
    n = len(P)
    out = np.zeros(n, dtype=int); ret = P[:, -1].copy(); day = np.full(n, 19)
    alive = np.ones(n, bool)
    for d in range(1, 20):  # T+1
        hit_t = alive & (H[:, d] >= tgt)
        hit_s = alive & (L[:, d] <= -s)
        if stop_first:
            take_t = hit_t & ~hit_s
        else:
            take_t = hit_t
        take_s = hit_s & ~take_t
        out[take_t] = 1; ret[take_t] = tgt; day[take_t] = d
        out[take_s] = -1; ret[take_s] = -s; day[take_s] = d
        alive &= ~(take_t | take_s)
        if not alive.any():
            break
    return out, ret, day

def analyse(P, H, L, label, mask=None):
    if mask is not None:
        P, H, L = P[mask], H[mask], L[mask]
    rows = []
    eventual20 = (H[:, 1:].max(1) >= 0.20)  # sellable window
    for s in STOPS:
        r = dict(label=label, n=len(P), stop=s, p_eventual20=eventual20.mean())
        for tgt in (0.10, 0.15, 0.20):
            o, _, _ = first_passage(P, H, L, s, tgt)
            r[f"p{tgt:.0%}before"] = (o == 1).mean()
        o, ret, day = first_passage(P, H, L, s, 0.20)
        o_opt, _, _ = first_passage(P, H, L, s, 0.20, stop_first=False)
        net = ret - FEE
        R = net / s
        stopped = o == -1
        # washout: after stop day, later high >= +20% (and >=+10%)
        later20 = np.zeros(len(P), bool); later10 = np.zeros(len(P), bool)
        for d in range(1, 19):
            m = stopped & (day == d)
            if m.any():
                later20[m] = H[m, d+1:].max(1) >= 0.20
                later10[m] = H[m, d+1:].max(1) >= 0.10
        r.update(
            p20_opt=(o_opt == 1).mean(), p_stop=stopped.mean(),
            p_expiry=(o == 0).mean(), avg_ret=net.mean(), med_ret=np.median(net),
            exp_R=R.mean(), med_R=np.median(R), win=(net > 0).mean(),
            hold_med=np.median(day + 1),
            wash20_all=later20.mean(),
            wash20_of_stopped=later20.sum() / max(stopped.sum(), 1),
            wash20_of_eventual=later20.sum() / max(eventual20.sum(), 1),
            wash10_all=later10.mean(),
            survive_eventual=(o == 1).sum() / max(eventual20.sum(), 1),
            # 3R target before stop
            p3R=(first_passage(P, H, L, s, 3 * s)[0] == 1).mean(),
            p2R=(first_passage(P, H, L, s, 2 * s)[0] == 1).mean(),
        )
        rows.append(r)
    return rows

P, H, L = z["P"], z["H"], z["L"]
RP, RH, RL = z["RP"], z["RH"], z["RL"]
rows = analyse(P, H, L, "形态全期")
rows += analyse(RP, RH, RL, "随机对照")
rows += analyse(P, H, L, "形态2017后", (meta.year >= 2017).values)
rows += analyse(P, H, L, "形态A级", (meta.breadth60 > 0.6).values)
rows += analyse(P, H, L, "形态C级", (meta.breadth60 < 0.5).values)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(BASE, "platform_narrow_stop_stats.csv"), index=False)
pd.set_option("display.width", 250)
for lab in ["形态全期", "随机对照", "形态A级", "形态C级", "形态2017后"]:
    d = df[df.label == lab]
    print(f"\n== {lab} n={d.n.iloc[0]} 无止损摸+20%(可卖窗)={d.p_eventual20.iloc[0]*100:.1f}%")
    print("止损  先+10% 先+15% 先+20%(乐观) 止损率 到期  期望R 中位R 均收益 胜率 洗掉+20(占全部/占止损/占本可+20) 赢家存活  先2R  先3R")
    for _, r in d.iterrows():
        print(f"{r.stop*100:4.1f}% {r['p10%before']*100:5.1f}% {r['p15%before']*100:5.1f}% "
              f"{r['p20%before']*100:5.1f}%({r.p20_opt*100:.1f}%) {r.p_stop*100:5.1f}% {r.p_expiry*100:4.1f}% "
              f"{r.exp_R:+.3f} {r.med_R:+.2f} {r.avg_ret*100:+.2f}% {r.win*100:.1f}% "
              f"{r.wash20_all*100:.1f}%/{r.wash20_of_stopped*100:.1f}%/{r.wash20_of_eventual*100:.1f}% "
              f"{r.survive_eventual*100:.1f}% {r.p2R*100:.1f}% {r.p3R*100:.1f}%")
