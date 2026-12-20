#!/usr/bin/env python3
import os, itertools, json
import numpy as np, pandas as pd
BASE=os.path.dirname(os.path.abspath(__file__))
df=pd.read_csv(os.path.join(BASE,"trough2_signals.csv"),parse_dates=["date"])
for c in ["higher_low","higher_low_strict","spring","sec_test","vol_seq","vol_seq_loose","sharp","grind","rs_newhi10","mkt_above20","mkt_above60","stock_leads"]:
    df[c]=df[c].astype(str).isin(["True","true","1"])
df["year"]=df.date.dt.year
YEARS=17.9

def boot(x,months,B=1000,seed=42):
    x=np.asarray(x,float); months=np.asarray(months)
    if len(x)<30: return (np.nan,np.nan)
    uniq=np.unique(months); groups=[x[months==m] for m in uniq]
    rng=np.random.default_rng(seed); means=[]
    for _ in range(B):
        pick=rng.choice(len(uniq),size=len(uniq),replace=True)
        means.append(np.concatenate([groups[i] for i in pick]).mean())
    return float(np.percentile(means,2.5)),float(np.percentile(means,97.5))

def stats(d,label):
    if len(d)==0: return dict(label=label,n=0)
    d=d.sort_values("date"); r=d.r_trail.values
    streak=mx=0
    for x in r:
        streak=streak+1 if x<=0 else 0; mx=max(mx,streak)
    lo,hi=boot(r,d.date.dt.strftime("%Y-%m").values)
    post=d[d.year>=2017]; pre=d[d.year<2017]
    return dict(label=label,n=len(d),per_year=len(d)/YEARS,r=r.mean(),r_med=np.median(r),
        ci_lo=lo,ci_hi=hi,win=(r>0).mean(),streak=mx,
        r_pre=pre.r_trail.mean() if len(pre) else np.nan,n_pre=len(pre),
        r_post=post.r_trail.mean() if len(post) else np.nan,n_post=len(post),
        win_post=(post.r_trail>0).mean() if len(post) else np.nan,
        mfe50=(d.mfe60>=0.5).mean(),width=d.width.median())

def show(rows):
    out=pd.DataFrame(rows)
    pd.set_option("display.width",250)
    print(out.to_string(index=False,float_format=lambda x:f"{x:.3f}"))
    return out

print("=== BASE ===")
show([stats(df,"base main dd>=25%")])

layers={
 # 1 RS
 "RS dd60>-15%": df.rs_dd60>-0.15,
 "RS dd60>-10%": df.rs_dd60>-0.10,
 "RS slope20>0": df.rs_slope20>0,
 "RS slope20>5%": df.rs_slope20>0.05,
 "RS newhi10": df.rs_newhi10,
 "dd shallower than mkt (dd_vs_mkt>0)": df.dd_vs_mkt>0,
 "stock leads (mkt<MA20)": df.stock_leads,
 "stock leads + RS slope20>0": df.stock_leads&(df.rs_slope20>0),
 # 2 market env
 "mkt above MA20": df.mkt_above20,
 "mkt above MA60": df.mkt_above60,
 "mkt dd250<-20%": df.mkt_dd250<-0.20,
 "mkt dd250 -20..-10%": (df.mkt_dd250>=-0.20)&(df.mkt_dd250<-0.10),
 "breadth60<0.2": df.breadth60<0.2,
 "breadth60 0.2-0.5": (df.breadth60>=0.2)&(df.breadth60<0.5),
 "breadth60>0.5": df.breadth60>=0.5,
 "within 20d after ZBT": df.days_since_zbt<=20,
 "within 60d after ZBT": df.days_since_zbt<=60,
 "within 20d after breadth thrust": df.days_since_bt<=20,
 "ZBT60 + mkt dd250<-15%": (df.days_since_zbt<=60)&(df.mkt_dd250<-0.15),
 # 3 higher low / wyckoff
 "higher_low": df.higher_low,
 "higher_low_strict": df.higher_low_strict,
 "spring": df.spring,
 "sec_test": df.sec_test,
 "higher_low or sec_test": df.higher_low|df.sec_test,
 "hl_ratio>5%": df.hl_ratio>0.05,
 # 4 volume sequence
 "vol_seq (panic>=2,dry<0.7)": df.vol_seq,
 "vol_seq_loose": df.vol_seq_loose,
 "panic_volr>=2.5": df.panic_volr>=2.5,
 "dryup<0.6": df.dryup<0.6,
 "volr confirm 1.2-2": (df.volr>=1.2)&(df.volr<2),
 # 5 speed
 "sharp (hi<=25d)": df.sharp,
 "grind (hi>=45d)": df.grind,
 "mid speed 26-44d": (~df.sharp)&(~df.grind),
 "days_below_ma60>=60": df.days_below_ma60>=60,
 "days_below_ma60<30": df.days_below_ma60<30,
 "bounce_from_lo20<10%": df.bounce_from_lo20<0.10,
 "bounce_from_lo20>=15%": df.bounce_from_lo20>=0.15,
 "dd<=-35%": df.dd<=-0.35,
 "dd<=-45%": df.dd<=-0.45,
}
print("\n=== SINGLE LAYERS (marginal vs base) ===")
rows=[stats(df[m],k) for k,m in layers.items()]
lay=show(rows); lay.to_csv(os.path.join(BASE,"trough2_layers.csv"),index=False)

# pure market timing benchmark: buy EW index next day after ZBT, hold 60d; and breadth thrust
mkt=pd.read_csv(os.path.join(BASE,"trough2_market.csv"),parse_dates=["date"])
for ev in ["zbt_event","breadth_thrust"]:
    idx=np.where(mkt[ev].astype(str).isin(["True","true","1"]).values)[0]
    rets=[]
    for i in idx:
        if i+61<len(mkt): rets.append((mkt.date[i],mkt.idx[i+61]/mkt.idx[i+1]-1))
    r=pd.DataFrame(rets,columns=["date","ret60"])
    print(f"\nMarket timing {ev}: n={len(r)} mean60d={r.ret60.mean():.3f} med={r.ret60.median():.3f} win={(r.ret60>0).mean():.2f} post2017 mean={r[r.date.dt.year>=2017].ret60.mean():.3f} n_post={len(r[r.date.dt.year>=2017])}")
# unconditional 60d index return
u=mkt.idx.shift(-60)/mkt.idx-1
print(f"Uncond index 60d: mean={u.mean():.3f} med={u.median():.3f}")

# combo search: candidate filters, select on pre-2017, validate post
cands={
 "RSslope>0": df.rs_slope20>0,
 "RSdd>-15": df.rs_dd60>-0.15,
 "leads": df.stock_leads,
 "mkt>MA20": df.mkt_above20,
 "mktdd250<-15": df.mkt_dd250<-0.15,
 "breadth<0.35": df.breadth60<0.35,
 "breadth>0.35": df.breadth60>=0.35,
 "ZBT60": df.days_since_zbt<=60,
 "BT20": df.days_since_bt<=20,
 "HL": df.higher_low,
 "spring": df.spring,
 "sectest": df.sec_test,
 "volseq": df.vol_seq_loose,
 "sharp": df.sharp,
 "grind": df.grind,
 "dd35": df.dd<=-0.35,
 "bounce<12": df.bounce_from_lo20<0.12,
 "volr<2": df.volr<2,
}
keys=list(cands)
results=[]
for k in range(2,6):
    for combo in itertools.combinations(keys,k):
        m=np.ones(len(df),bool)
        for c in combo: m&=cands[c].values
        d=df[m]
        if len(d)<200 or len(d)>6000: continue
        pre=d[d.year<2017]; post=d[d.year>=2017]
        if len(pre)<80 or len(post)<80: continue
        results.append(dict(combo="+".join(combo),n=len(d),per_year=len(d)/YEARS,
            r=d.r_trail.mean(),r_pre=pre.r_trail.mean(),r_post=post.r_trail.mean(),
            n_post=len(post),win=(d.r_trail>0).mean(),win_post=(post.r_trail>0).mean()))
res=pd.DataFrame(results)
res.to_csv(os.path.join(BASE,"trough2_combos.csv"),index=False)
print(f"\ncombos evaluated {len(res)}")
print("\n=== TOP by PRE-2017 R (selection), see post ===")
print(res.sort_values("r_pre",ascending=False).head(15).to_string(index=False,float_format=lambda x:f"{x:.3f}"))
print("\n=== TOP by POST R among n/year<=120 (for reference, overfit-prone) ===")
print(res[res.per_year<=120].sort_values("r_post",ascending=False).head(15).to_string(index=False,float_format=lambda x:f"{x:.3f}"))
print("\n=== combos positive both eras, per_year 20-120, sorted by min(pre,post) ===")
sel=res[(res.r_pre>0.15)&(res.r_post>0.15)&(res.per_year>=15)&(res.per_year<=150)].copy()
sel["min_r"]=sel[["r_pre","r_post"]].min(axis=1)
print(sel.sort_values("min_r",ascending=False).head(20).to_string(index=False,float_format=lambda x:f"{x:.3f}"))
