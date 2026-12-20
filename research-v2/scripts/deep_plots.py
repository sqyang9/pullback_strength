#!/usr/bin/env python3
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from replicate import load_stock, BASE, DATA

plt.rcParams["font.family"] = ["DejaVu Sans"]
s = pd.read_csv(os.path.join(BASE,"strict_features.csv"), parse_dates=["date"])
stats = json.load(open(os.path.join(BASE,"deep_stats.json")))

# (a) group R + hit rate
groups = [("all","All strict"),("struct_平台型","Platform"),("struct_普通","Normal"),
          ("struct_加速末端","Accelerated"),("era_2009-2016","2009-16"),("era_2017-2026","2017-26"),
          ("2017-2026_平台型","Platform 2017+"),("2017-2026_加速末端","Accel 2017+"),
          ("filter_剔除加速末端","Drop accel"),("filter_平台+距MA60<12%","Platform+MA60<12%")]
fig, ax1 = plt.subplots(figsize=(13,5.5))
x = np.arange(len(groups))
r = [stats[k]["r_mean"] for k,_ in groups]
lo = [stats[k]["r_mean"]-stats[k]["ci_lo"] for k,_ in groups]
hi = [stats[k]["ci_hi"]-stats[k]["r_mean"] for k,_ in groups]
hit = [stats[k]["hit10"]*100 for k,_ in groups]
ax1.bar(x, r, color=["#888","#2e7d32","#f9a825","#c62828","#888","#888","#2e7d32","#c62828","#1565c0","#2e7d32"], alpha=.85)
ax1.errorbar(x, r, yerr=[lo,hi], fmt="none", ecolor="k", capsize=4, lw=1)
ax1.axhline(0, color="k", lw=.8)
ax1.set_ylabel("Mean R (trailing exit), 95% block-bootstrap CI")
ax1.set_xticks(x); ax1.set_xticklabels([f"{lab}\nn={stats[k]['n']}" for k,lab in groups], fontsize=9)
for i,(k,_) in enumerate(groups):
    ax1.text(i, r[i]+0.06, f"{r[i]:+.2f}R", ha="center", fontsize=9, fontweight="bold")
ax2 = ax1.twinx()
ax2.plot(x, hit, "o--", color="#6a1b9a", lw=1.5, label="MFE20>=10% hit %")
ax2.set_ylabel("MFE20 >= +10% hit rate (%)", color="#6a1b9a"); ax2.set_ylim(25,60)
ax1.set_title("Where the R is: platform-type pullbacks carry the pool; accelerated ones only carry hit rate")
plt.tight_layout(); plt.savefig(os.path.join(BASE,"deep_groups.png"), dpi=130); plt.close()

# (c) cumulative R
fig, ax = plt.subplots(figsize=(13,5.5))
for mask, lab, col in [(np.ones(len(s),bool),"All strict (916)","#888"),
                       (s.struct!="加速末端","Drop accelerated (329)","#1565c0"),
                       (s.struct=="平台型","Platform only (98)","#2e7d32"),
                       (s.struct=="加速末端","Accelerated only (587)","#c62828")]:
    d = s[mask].sort_values("date")
    ax.plot(d.date, d.r_trail.cumsum(), label=lab, color=col, lw=1.6)
ax.axhline(0,color="k",lw=.8); ax.legend(); ax.grid(alpha=.2)
ax.set_ylabel("Cumulative R (per-signal, not account return)")
ax.set_title("Cumulative R by signal date: filtering to platform keeps most R with 11% of trades")
plt.tight_layout(); plt.savefig(os.path.join(BASE,"deep_cumr.png"), dpi=130); plt.close()

# (b) cases: 4 platform + 4 accelerated, fixed seed, qfq prices
def draw(ax, row):
    df = load_stock(os.path.join(DATA, row.sym + ".pkl"))
    t1 = int(row.t1); lo_i, hi_i = max(0,t1-70), min(len(df), t1+61)
    d = df.iloc[lo_i:hi_i].reset_index(drop=True); c = t1-lo_i
    E = d.close[c]; P = E*(1-row.width)
    for j, rr in d.iterrows():
        col = "#d32f2f" if rr.close>=rr.open else "#2e7d32"
        ax.plot([j,j],[rr.low,rr.high],color=col,lw=.7)
        ax.add_patch(Rectangle((j-.35,min(rr.open,rr.close)),.7,max(abs(rr.close-rr.open),E*.0005),color=col))
    for w in (20,60):
        ax.plot(np.arange(len(d)), df.close.rolling(w).mean().iloc[lo_i:hi_i].values, lw=.9, label=f"MA{w}")
    ax.axhline(P,color="purple",ls=":",lw=1.2); ax.axhline(E,color="blue",ls=":",lw=1)
    ax.annotate("BUY",(c,E),xytext=(c-16,E*1.10),color="blue",fontsize=9,arrowprops=dict(arrowstyle="->",color="blue"))
    maxc, ei, ep = E, len(d)-1, d.close[len(d)-1]
    for k in range(c+1,len(d)):
        protect = max(P, .85*maxc)
        if d.low[k] <= protect:
            ei, ep = k, (d.open[k] if d.open[k]<protect else protect); break
        maxc = max(maxc, d.close[k])
    ax.annotate(f"SELL R={row.r_trail:.2f}",(ei,ep),xytext=(ei-18,ep*.88),color="darkred",fontsize=9,
                arrowprops=dict(arrowstyle="->",color="darkred"))
    ax.set_title(f"{row.sym} {str(row.date.date())} box60={row.box60:.0%} pre60={row.ret60_pre:+.0%} "
                 f"distMA60={row.dist_ma60:+.0%} MFE20={row.mfe20:.0%} R={row.r_trail:.2f}", fontsize=9)
    ax.legend(fontsize=7,loc="upper left"); ax.grid(alpha=.2)
    ticks = np.arange(0,len(d),25)
    ax.set_xticks(ticks); ax.set_xticklabels([str(d.date[t].date()) for t in ticks],rotation=30,fontsize=7)

for struct, fname in [("平台型","deep_cases_platform.png"),("加速末端","deep_cases_accelerated.png")]:
    samp = s[s.struct==struct].sample(4, random_state=42).sort_values("date")
    print(struct, samp[["sym","date","r_trail","mfe20"]].to_string())
    fig, axes = plt.subplots(2,2,figsize=(15,10))
    for ax,(_,row) in zip(axes.flat, samp.iterrows()): draw(ax,row)
    fig.suptitle(f"Random 4 signals (seed=42, qfq prices; BUY=T1 close, purple=pivot stop)", fontsize=12)
    plt.tight_layout(); plt.savefig(os.path.join(BASE,fname), dpi=130); plt.close()
print("done")
