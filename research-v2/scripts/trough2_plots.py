#!/usr/bin/env python3
import os, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
BASE=os.path.dirname(os.path.abspath(__file__))
df=pd.read_csv(os.path.join(BASE,"trough2_signals.csv"),parse_dates=["date","buy_date","exit_date"])
for c in ["higher_low","spring","sec_test","vol_seq_loose","grind","mkt_above20"]:
    df[c]=df[c].astype(str).isin(["True","true","1"])
df["year"]=df.date.dt.year

def boot(x,months,B=2000,seed=42):
    x=np.asarray(x,float); months=np.asarray(months)
    uniq=np.unique(months); groups=[x[months==m] for m in uniq]
    rng=np.random.default_rng(seed); means=[]
    for _ in range(B):
        pick=rng.choice(len(uniq),size=len(uniq),replace=True)
        means.append(np.concatenate([groups[i] for i in pick]).mean())
    return float(np.percentile(means,2.5)),float(np.percentile(means,97.5))

def stats(d,label):
    d=d.sort_values("date"); r=d.r_trail.values
    streak=mx=0
    for x in r: streak=streak+1 if x<=0 else 0; mx=max(mx,streak)
    lo,hi=boot(r,d.date.dt.strftime("%Y-%m").values)
    post=d[d.year>=2017]; pre=d[d.year<2017]
    return dict(label=label,n=len(d),per_year=len(d)/17.9,r=r.mean(),r_med=np.median(r),ci_lo=lo,ci_hi=hi,
        win=(r>0).mean(),streak=mx,r_pre=pre.r_trail.mean(),n_pre=len(pre),
        r_post=post.r_trail.mean(),n_post=len(post),win_post=(post.r_trail>0).mean(),
        mfe50=(d.mfe60>=0.5).mean(),width=d.width.median())

funnel=[
 ("Base trough\n(dd>=25%,cross MA20,vol>=1.2)", np.ones(len(df),bool)),
 ("+ grind: hi>=45d ago", df.grind.values),
 ("+ below MA60 >=45d", df.grind.values&(df.days_below_ma60>=45).values),
 ("+ mkt dd250<-15%", df.grind.values&(df.days_below_ma60>=45).values&(df.mkt_dd250<-0.15).values),
 ("FINAL: below60+RS>-15%+volr<2", ((df.days_below_ma60>=60)&(df.rs_dd60>-0.15)&(df.volr<2)).values),
 ("FINAL loose: below60+RS>-15%", ((df.days_below_ma60>=60)&(df.rs_dd60>-0.15)).values),
]
rows=[stats(df[m],k) for k,m in funnel]
fin=pd.DataFrame(rows); fin.to_csv(os.path.join(BASE,"trough2_final.csv"),index=False)
print(fin.to_string(index=False,float_format=lambda x:f"{x:.3f}"))

fig,axes=plt.subplots(1,2,figsize=(14,5.5))
labels=[r["label"] for r in rows]; x=np.arange(len(rows))
axes[0].bar(x,[r["n"] for r in rows],color="#4472c4"); axes[0].set_yscale("log")
axes[0].set_xticks(x); axes[0].set_xticklabels(labels,fontsize=7,rotation=20,ha="right")
axes[0].set_ylabel("signals (log)"); axes[0].set_title("Iteration funnel: sample size")
for i,r in enumerate(rows): axes[0].text(i,r["n"]*1.15,f'{r["n"]:,}\n{r["per_year"]:.0f}/yr',ha="center",fontsize=8)
axes[1].bar(x,[r["r"] for r in rows],color="#70ad47",label="all")
axes[1].bar(x,[r["r_post"] for r in rows],color="#ed7d31",alpha=0.85,label="2017+")
axes[1].errorbar(x,[r["r"] for r in rows],yerr=[[r["r"]-r["ci_lo"] for r in rows],[r["ci_hi"]-r["r"] for r in rows]],fmt="none",ecolor="black",capsize=3)
axes[1].axhline(0,color="black",lw=0.8); axes[1].axhline(0.89,color="purple",ls="--",label="platform balanced +0.89R")
axes[1].set_xticks(x); axes[1].set_xticklabels(labels,fontsize=7,rotation=20,ha="right")
axes[1].set_ylabel("mean R (trailing exit)"); axes[1].set_title("Mean R with month-block bootstrap 95% CI"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(BASE,"trough2_funnel.png"),dpi=130); plt.close()

# final cases random 6 seed42
final=df[(df.days_below_ma60>=60)&(df.rs_dd60>-0.15)&(df.volr<2)].copy()
final.to_csv(os.path.join(BASE,"trough2_final_signals.csv"),index=False)
samp=final.sample(6,random_state=42).sort_values("date")
print(samp[["sym","date","r_trail","width","rs_dd60","days_below_ma60"]].to_string())

def load_stock(sym):
    d=pickle.load(open(os.path.join(BASE,"data",sym+".pkl"),"rb"))
    kl=pd.DataFrame(d["kline"]); kl["date"]=pd.to_datetime(kl["day"])
    for c in ["open","high","low","close","volume"]: kl[c]=kl[c].astype(float)
    kl=kl.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    fac=sorted([(pd.Timestamp(x["d"]),float(x["f"])) for x in d["factor"]])
    if fac:
        fd=np.array([x[0].value for x in fac]); fv=np.array([x[1] for x in fac])
        idx=np.searchsorted(fd,kl["date"].values.astype("datetime64[ns]").astype(np.int64),side="right")-1
        f=np.where(idx>=0,fv[np.maximum(idx,0)],fv[0])
        for c in ["open","high","low","close"]: kl[c]=kl[c].values/f
    return kl[(kl.close>0)&(kl.volume>0)].reset_index(drop=True)

fig,axes=plt.subplots(3,2,figsize=(15,13))
for ax,(_,s) in zip(axes.flat,samp.iterrows()):
    d0=load_stock(s.sym)
    i=d0.index[d0.date==s.date]
    if len(i)==0: ax.set_title(f"{s.sym} no data"); continue
    T=i[0]; lo=max(0,T-90); hi=min(len(d0),T+61)
    d=d0.iloc[lo:hi].reset_index(drop=True); x=np.arange(len(d)); c=T-lo
    for j,row in d.iterrows():
        col="#d32f2f" if row.close>=row.open else "#2e7d32"
        ax.plot([j,j],[row.low,row.high],color=col,lw=0.7)
        ax.add_patch(Rectangle((j-0.35,min(row.open,row.close)),0.7,max(abs(row.close-row.open),s.E*0.0005),color=col))
    for w in [20,60]:
        ma=d0.close.rolling(w).mean().iloc[lo:hi].values
        ax.plot(x,ma,lw=0.9,label=f"MA{w}")
    ax.axhline(s.stop,color="purple",ls=":",lw=1.2); ax.text(0,s.stop*1.01,f"stop {s.stop:.2f}",color="purple",fontsize=8)
    ax.annotate("CONFIRM\nbuy next open",(c,d.close[c]),xytext=(c-18,d.close[c]*1.12),color="blue",fontsize=9,
                arrowprops=dict(arrowstyle="->",color="blue"))
    ei=d0.index[d0.date==s.exit_date]
    if len(ei):
        ex=ei[0]-lo
        if 0<=ex<len(d):
            ax.annotate(f"SELL {s.exit_p:.2f}\nR={s.r_trail:.2f}",(ex,s.exit_p),xytext=(max(ex-18,0),s.exit_p*0.88),color="darkred",fontsize=9,
                        arrowprops=dict(arrowstyle="->",color="darkred"))
    ax.set_title(f"{s.sym} {s.date.date()} width={s.width:.1%} RSdd={s.rs_dd60:.1%} belowMA60={int(s.days_below_ma60)}d R={s.r_trail:.2f}",fontsize=10)
    ax.legend(fontsize=7,loc="upper left"); ax.grid(alpha=0.2)
    ticks=x[::25]; ax.set_xticks(ticks); ax.set_xticklabels([str(d.date[t].date()) for t in ticks],rotation=30,fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(BASE,"trough2_cases6.png"),dpi=130); plt.close()
print("plots done")
