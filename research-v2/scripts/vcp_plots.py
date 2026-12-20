#!/usr/bin/env python3
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import vcp

BASE = os.path.dirname(os.path.abspath(__file__))
res = pd.read_csv(os.path.join(BASE, "vcp_trades.csv"), parse_dates=["date", "exit_date"])

# ---- summary chart ----
order = ["strict", "strict_fixed", "loose", "loose_fixed", "ctrl_fixed", "ctrl_swing"]
labels = {"strict": "VCP strict\n(swing stop)", "strict_fixed": "VCP strict\n(7.5% stop)",
          "loose": "VCP loose\n(swing stop)", "loose_fixed": "VCP loose\n(7.5% stop)",
          "ctrl_fixed": "Trend+break60\n(7.5% stop)", "ctrl_swing": "Trend+break60\n(swing stop)"}
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, metric, title in [(axes[0], "r", "Mean R (month-block bootstrap 95% CI)"),
                          (axes[1], "win", "Win rate / trades per year")]:
    xs, ys, los, his, ann = [], [], [], [], []
    for i, g in enumerate(order):
        d = res[res.group == g]
        st = vcp.stats(d)
        xs.append(i)
        if metric == "r":
            ys.append(st["r_mean"]); los.append(st["r_mean"] - st["ci_lo"]); his.append(st["ci_hi"] - st["r_mean"])
            ann.append(f"n={st['n']}\n{st['per_year']:.0f}/yr")
        else:
            ys.append(st["win"] * 100); los.append(0); his.append(0)
            ann.append(f"{st['per_year']:.0f}/yr\nstreak {st['max_streak']}")
    ax.bar(xs, ys, color=["#c62828" if "strict" in g else "#ef6c00" if "loose" in g else "#607d8b" for g in order])
    if metric == "r":
        ax.errorbar(xs, ys, yerr=[los, his], fmt="none", ecolor="black", capsize=4)
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(0.89, color="green", ls="--", lw=1)
        ax.text(5.4, 0.92, "platform balanced +0.89R", color="green", ha="right", fontsize=8)
    for x, y, a in zip(xs, ys, ann):
        ax.text(x, y + (0.03 if metric == "r" else 1), a, ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels([labels[g] for g in order], fontsize=8)
    ax.set_title(title); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(BASE, "vcp_summary.png"), dpi=130)
print("vcp_summary.png")

# ---- cumulative R: strict vs loose subsample note (all trades, chronological) ----
fig, ax = plt.subplots(figsize=(11, 5))
for g, col in [("strict", "#c62828"), ("loose", "#ef6c00"), ("ctrl_fixed", "#607d8b")]:
    d = res[res.group == g].sort_values("date")
    ax.plot(d.date, d.r.cumsum(), label=f"{g} (n={len(d)})", color=col)
ax.axhline(0, color="black", lw=0.8); ax.legend(); ax.grid(alpha=0.3)
ax.set_title("Cumulative R (all trades, not capital-weighted)")
plt.tight_layout(); plt.savefig(os.path.join(BASE, "vcp_cumr.png"), dpi=130)
print("vcp_cumr.png")

# ---- random 6 strict cases ----
strict = res[res.group == "strict"].copy()
samp = strict.sample(6, random_state=42).sort_values("date")
print(samp[["sym", "date", "width", "r", "nlegs", "depths"]].to_string())
fig, axes = plt.subplots(3, 2, figsize=(15, 13))
for ax, (_, s) in zip(axes.flat, samp.iterrows()):
    df = vcp.load_stock(os.path.join(BASE, "data", s.sym + ".pkl"))
    t = int(s.t_idx)
    lo = max(0, t - 160); hi = min(len(df), t + 65)
    d = df.iloc[lo:hi].reset_index(drop=True); x = np.arange(len(d))
    for j, row in d.iterrows():
        col = "#d32f2f" if row.close >= row.open else "#2e7d32"
        ax.plot([j, j], [row.low, row.high], color=col, lw=0.7)
        ax.add_patch(Rectangle((j - 0.35, min(row.open, row.close)), 0.7,
                               max(abs(row.close - row.open), s.entry * 0.0005), color=col))
    for w in (50, 150, 200):
        ma = df.close.rolling(w).mean().iloc[lo:hi].values
        ax.plot(x, ma, lw=0.9, label=f"MA{w}")
    # contraction legs
    for leg in str(s.legs).split(";"):
        a, b = leg.split("->"); hi_i, hi_p = a.split(":"); lo_i, lo_p = b.split(":")
        ax.plot([int(hi_i) - lo, int(lo_i) - lo], [float(hi_p), float(lo_p)],
                color="purple", lw=1.6, marker="o", ms=3)
    ax.axhline(s.pivot, color="purple", ls=":", lw=1.2)
    ax.text(0, s.pivot * 1.01, f"pivot {s.pivot:.2f}", color="purple", fontsize=8)
    ax.axhline(s.stop, color="darkred", ls=":", lw=1.2)
    ax.text(0, s.stop * 0.99, f"stop {s.stop:.2f}", color="darkred", fontsize=8)
    ax.annotate(f"BUY {s.entry:.2f}", (t + 1 - lo, s.entry), xytext=(t - lo - 45, s.entry * 1.12),
                color="blue", fontsize=9, arrowprops=dict(arrowstyle="->", color="blue"))
    xi = df.index[df.date == s.exit_date]
    if len(xi):
        xi = xi[0] - lo
        ax.annotate(f"SELL R={s.r:.2f}", (xi, d.close[min(xi, len(d)-1)]),
                    xytext=(max(xi - 45, 0), s.entry * 0.86), color="darkred", fontsize=9,
                    arrowprops=dict(arrowstyle="->", color="darkred"))
    ax.set_title(f"{s.sym} trigger {s.date.date()} legs={int(s.nlegs)} depths={s.depths} "
                 f"width={s.width:.1%} R={s.r:.2f}", fontsize=10)
    ax.legend(fontsize=7, loc="upper left"); ax.grid(alpha=0.2)
    ticks = x[::30]; ax.set_xticks(ticks)
    ax.set_xticklabels([str(d.date[k].date()) for k in ticks], rotation=30, fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(BASE, "vcp_cases6.png"), dpi=130)
print("vcp_cases6.png")
