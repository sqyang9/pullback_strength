#!/usr/bin/env python3
"""平台站稳 v2 四种退出事先定义 + 组合消融. 9795笔20日路径.
价格: 盘中 -8% (最后防线, 宽于结构) ; 结构: 收盘<=pivot (entry_width);
时间: 第5日收盘<=0且5日MFE<3% 或 第10日收盘<+2%且10日MFE<5% (预期迟迟不发生);
逻辑: 跟随假设失效 = 前5日内连续2日收盘<买入价-2% 且从未摸+3% (站稳后应跟随, 反而持续弱于买点)
退出: T+1起; 盘中价格止损优先于收盘类; 收盘类按当日收盘价 (近似可执行, 实际次日开盘有滑点);
无止盈持有至20日 vs +20%封顶对照. 摩擦0.30%. R以结构距离entry_width为1R (中位4.85%).
右尾保留: 本可摸+20%者中, 退出>=+10%/+15%占比, 及赢家退出/MFE捕获率.
"""
import os, numpy as np, pandas as pd
BASE=os.path.dirname(os.path.abspath(__file__)); FEE=0.003
z=np.load(os.path.join(BASE,"platform_forward20_paths.npz")); P,H,L=z["P"],z["H"],z["L"]
meta=pd.read_csv(os.path.join(BASE,"platform_forward20_meta.csv"),parse_dates=["entry_date"])
q=pd.read_csv(os.path.join(BASE,"platform_forming_5pct_candidate_trades.csv"),parse_dates=["entry_date"])
j=meta.merge(q[["sym","entry_date","entry_width","vol_r","width"]],on=["sym","entry_date"],how="left")
assert j.entry_width.notna().all()
pivot_ret=-j.entry_width.values  # close<=pivot iff P<=pivot_ret approx (width=(entry-pivot)/entry)
Runit=j.entry_width.values

def sim(price=0.08, structure=True, time_=True, logic=True, cap=None, t5mfe=0.03, t10mfe=0.05):
    n=len(P); ret=P[:,-1].copy(); day=np.full(n,19); kind=np.array(["到期20日"]*n,dtype=object); alive=np.ones(n,bool)
    mfe_sofar=np.maximum.accumulate(H,axis=1)
    for d in range(1,20):
        # intraday price stop / cap, stop first
        hit_p=alive&(L[:,d]<=-price) if price else np.zeros(n,bool)
        hit_c=alive&(H[:,d]>=cap)&~hit_p if cap else np.zeros(n,bool)
        ret[hit_p]=-(price or 0); day[hit_p]=d; kind[hit_p]="价格止损"
        ret[hit_c]=(cap or 0); day[hit_c]=d; kind[hit_c]="止盈封顶"
        alive&=~(hit_p|hit_c)
        if d==19: break
        # close-based, priority structure > logic > time
        exits=[]
        if structure: exits.append(("结构止损", alive&(P[:,d]<=pivot_ret)))
        if logic and d<=5:
            weak2=(P[:,d]<-0.02)&(P[:,d-1]<-0.02)&(mfe_sofar[:,d]<0.03)
            exits.append(("逻辑止损", alive&weak2))
        if time_:
            t=np.zeros(n,bool)
            if d==4: t=(P[:,d]<=0)&(mfe_sofar[:,d]<t5mfe)   # 第5日 idx4
            if d==9: t=(P[:,d]<0.02)&(mfe_sofar[:,d]<t10mfe) # 第10日
            exits.append(("时间止损", alive&t))
        for name,m in exits:
            m=m&alive
            ret[m]=P[m,d]; day[m]=d; kind[m]=name; alive&=~m
    return ret,day,kind

def stats(label,mask=None,**kw):
    ret,day,kind=sim(**kw)
    if mask is not None: ret,day,kind=ret[mask],day[mask],kind[mask]
    net=ret-FEE; R=net/(Runit[mask] if mask is not None else Runit)
    mfe=H[mask].max(1) if mask is not None else H.max(1)
    ev20=mfe>=0.20; ev10=mfe>=0.10
    r=dict(label=label,n=len(ret),exp_R=R.mean(),med_R=np.median(R),avg_ret=net.mean(),med_ret=np.median(net),
           win=(net>0).mean(),p_loss5=(net<=-0.05).mean(),hold_med=np.median(day+1),hold_mean=(day+1).mean(),exp_R_per10d=R.mean()/((day+1).mean())*10,
           tail20_n=int(ev20.sum()),tail_capture10=(ret[ev20]>=0.10).mean(),tail_capture15=(ret[ev20]>=0.15).mean(),
           tail_avg_exit=ret[ev20].mean(),capture_ratio=np.median(np.clip(ret[ev10],-1,None)/mfe[ev10]),
           right_tail_share=R[R>2].sum()/R.sum() if R.sum()>0 else np.nan,
           p_R2=(R>=2).mean(),p_R3=(R>=3).mean())
    for k in ["价格止损","结构止损","时间止损","逻辑止损","止盈封顶","到期20日"]:
        r["exit_"+k]=(kind==k).mean()
    return r

rows=[]
rows.append(stats("无退出(20日到期)",price=None,structure=False,time_=False,logic=False))
rows.append(stats("仅价格-8%",structure=False,time_=False,logic=False))
rows.append(stats("价格+结构",time_=False,logic=False))
rows.append(stats("价格+结构+时间",logic=False))
rows.append(stats("价格+结构+逻辑",time_=False))
rows.append(stats("四种全开"))
rows.append(stats("四种全开+20%封顶",cap=0.20))
rows.append(stats("仅结构(pivot收盘)",price=None,time_=False,logic=False))
rows.append(stats("四种全开 时间放宽",t5mfe=0.02,t10mfe=0.03))
rows.append(stats("四种全开 时间收紧",t5mfe=0.05,t10mfe=0.08))
for p in [0.06,0.10]:
    rows.append(stats(f"四种全开 价格-{p:.0%}",price=p))
for lab,mask in [("四种全开 A级",(j.breadth60>0.6).values),("四种全开 C级",(j.breadth60<0.5).values),
                 ("四种全开 2017后",(j.year>=2017).values),("仅价格 A级",(j.breadth60>0.6).values)]:
    kw=dict(structure=False,time_=False,logic=False) if "仅价格" in lab else {}
    rows.append(stats(lab,mask=mask,**kw))
df=pd.DataFrame(rows); df.to_csv(os.path.join(BASE,"platform_exit4_stats.csv"),index=False)
pd.set_option("display.width",300)
print(df.round(3).to_string(index=False))
# exit-kind conditional outcomes for full
ret,day,kind=sim(); net=ret-FEE; R=net/Runit
print("\n四种全开 分退出:")
for k in ["价格止损","结构止损","逻辑止损","时间止损","到期20日"]:
    m=kind==k
    if m.sum(): print(f"{k}: {m.mean()*100:.1f}% n={m.sum()} 均收益{net[m].mean()*100:+.2f}% 中位{np.median(net[m])*100:+.2f}% 均R{R[m].mean():+.2f} 持有中位{np.median(day[m]+1):.0f}日 后续本可摸+20% {(H[m].max(1)>=0.2).mean()*100:.1f}%")
# time/logic trigger counterfactual: what if held to 20d
for name,kw in [("时间",dict(logic=False)),("逻辑",dict(time_=False))]:
    r2,d2,k2=sim(**kw); m=k2==(name+"止损")
    print(f"{name}止损触发{m.mean()*100:.1f}% 退出均{ (r2[m]-FEE).mean()*100:+.2f}% 若持有到期均{(P[m,-1]-FEE).mean()*100:+.2f}% 其中到期为正{(P[m,-1]>FEE).mean()*100:.1f}% 本可摸+20%{(H[m].max(1)>=0.2).mean()*100:.1f}%")
