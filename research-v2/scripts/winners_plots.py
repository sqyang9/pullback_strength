#!/usr/bin/env python3
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from replicate import load_stock, BASE, DATA
plt.rcParams["font.family"]=["DejaVu Sans"]

# 1 enrichment AUC (wave trough vs random)
E=pd.read_csv(os.path.join(BASE,"winners_enrichment.csv"))
e=E[E.ref=="random"].copy()
labels={"ret60_pre":"ret60_pre","ret20_pre":"ret20_pre","box60":"box60","dist_ma20":"dist_MA20",
"dist_ma60":"dist_MA60","ma20_slope":"MA20 slope","vol_ratio5":"vol ratio5","vol_ratio1":"vol ratio1",
"tr_comp":"TR compression","atr20":"ATR20","dist_prior_high":"dist prior high","drawdown60":"drawdown60",
"nlim20":"limit-ups20","pos_in_box":"pos in box","log_amount20":"log amount"}
e["lab"]=e.feat.map(labels); e=e.sort_values("auc")
fig,ax=plt.subplots(figsize=(9,6))
colors=["#2e7d32" if a>0.5 else "#c62828" for a in e.auc]
ax.barh(e.lab,e.auc-0.5,left=0.5,color=colors)
ax.axvline(0.5,color="k",lw=1); ax.set_xlim(0,1)
ax.set_xlabel("AUC: P(wave-start feature > random-point feature)  (0.5 = no enrichment)")
ax.set_title("Big-wave (>=50%/60d) trough features vs random points\n52,487 waves vs 29,820 random")
for i,a in enumerate(e.auc): ax.text(a+0.01,i,f"{a:.2f}",va="center",fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(BASE,"winners_enrichment.png"),dpi=140); plt.close()

# 2 score deciles valid
R=pd.read_csv(os.path.join(BASE,"score_results.csv"))
fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
for ax,sc in zip(axes,["score","score_big"]):
    d=R[R.label.str.startswith(sc+" decile")]
    x=np.arange(1,11)
    ax.bar(x,d.r_mean,color=["#2e7d32" if v>0 else "#c62828" for v in d.r_mean])
    ax.errorbar(x,d.r_mean,yerr=[d.r_mean-d.ci_lo,d.ci_hi-d.r_mean],fmt="none",ecolor="gray",capsize=2)
    ax.axhline(0,color="k",lw=1); ax.set_xlabel("score decile (train edges)"); ax.set_title(sc+" validation 2017-2026")
axes[0].set_ylabel("mean R (trailing exit)")
plt.tight_layout(); plt.savefig(os.path.join(BASE,"score_deciles.png"),dpi=140); plt.close()

# 3 wave cases: random 6, seed 42, gain>=80% to be visually clear? No: pure random from all waves
L=pd.read_csv(os.path.join(BASE,"winners_launch.csv"),parse_dates=["trough_date","launch_date"])
samp=L.sample(6,random_state=42).sort_values("trough_date")
print(samp[["sym","trough_date","launch_date","gain60","tax2"]].to_string())
fig,axes=plt.subplots(3,2,figsize=(15,13))
for ax,(_,s) in zip(axes.flat,samp.iterrows()):
    df=load_stock(os.path.join(DATA,s.sym+".pkl"))
    lo=max(0,int(s.trough)-60); hi=min(len(df),int(s.peak)+21)
    d=df.iloc[lo:hi].reset_index(drop=True); x=np.arange(len(d))
    for j,row in d.iterrows():
        col="#d32f2f" if row.close>=row.open else "#2e7d32"
        ax.plot([j,j],[row.low,row.high],color=col,lw=0.7)
        ax.add_patch(Rectangle((j-0.35,min(row.open,row.close)),0.7,
                     max(abs(row.close-row.open),row.close*0.0005),color=col))
    for w_ in [20,60]:
        ma=df.close.rolling(w_).mean().iloc[lo:hi].values
        ax.plot(x,ma,lw=0.9,label=f"MA{w_}")
    ti=int(s.trough)-lo; li=int(s.launch)-lo; pi=int(s.peak)-lo
    ax.annotate("TROUGH",(ti,d.low[ti]),xytext=(ti-8,d.low[ti]*0.92),color="blue",fontsize=9,
                arrowprops=dict(arrowstyle="->",color="blue"))
    ax.annotate("LAUNCH",(li,d.close[li]),xytext=(li-8,d.close[li]*1.12),color="purple",fontsize=9,
                arrowprops=dict(arrowstyle="->",color="purple"))
    ax.annotate("PEAK",(pi,d.high[pi]),xytext=(pi-8,d.high[pi]*1.05),color="darkred",fontsize=9,
                arrowprops=dict(arrowstyle="->",color="darkred"))
    ax.set_title(f"{s.sym} trough {str(s.trough_date.date())} gain60={s.gain60:.0%} type={s.launch_type}",fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=0.2)
    ticks=x[::20]; ax.set_xticks(ticks)
    ax.set_xticklabels([str(d.date[t].date()) for t in ticks],rotation=30,fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(BASE,"winners_cases6.png"),dpi=130); plt.close()
print("done")
