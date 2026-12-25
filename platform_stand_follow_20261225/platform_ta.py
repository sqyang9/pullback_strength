#!/usr/bin/env python3
"""Traditional TA indicators on platform stand-follow v2 candidates.
Features at trigger close only (causal), next-open entry outcomes from candidate file.
Stratify unconditional + within environment tiers; OLS controlling env/ret20/vol.
"""
import os, pickle, glob
import numpy as np, pandas as pd
from multiprocessing import Pool
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
BASE=os.path.dirname(os.path.abspath(__file__))
for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f): font_manager.fontManager.addfont(f)
plt.rcParams["font.family"]=font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
plt.rcParams["axes.unicode_minus"]=False

x=pd.read_csv(os.path.join(BASE,"platform_forming_5pct_candidate_trades.csv"),parse_dates=["date"])
m=pd.read_csv(os.path.join(BASE,"daily/2026-12-24/market.csv"),parse_dates=["date"]).sort_values("date")
m["mkt_ret20_pre"]=m.idx/m.idx.shift(20)-1
x=x.merge(m[["date","mkt_ret20_pre"]],on="date",how="left")
def tier(r):
    if r.breadth60>0.9 or (r.breadth60>0.8 and r.mkt_ret20_pre>0.10): return "S"
    if r.breadth60>0.8: return "A"
    if r.breadth60<=0.6 and r.mkt_ret20_pre>0.05: return "B"
    return "C"
x["env"]=x.apply(tier,axis=1)
need={s:g[["d"]].values.ravel().tolist() for s,g in x.groupby("sym")}

def ema(a,n): return pd.Series(a).ewm(span=n,adjust=False).mean().values
def sma(a,n): return pd.Series(a).rolling(n).mean().values

def work(item):
    sym,ds=item
    path=os.path.join(BASE,"data",sym+".pkl")
    try:
        with open(path,"rb") as fh: obj=pickle.load(fh)
        raw,fac=obj["kline"],obj["factor"]
    except Exception: return []
    df=pd.DataFrame(raw); df["date"]=pd.to_datetime(df["day"])
    for c in ["open","high","low","close","volume"]: df[c]=df[c].astype(float)
    df=df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    facs=sorted([(pd.Timestamp(z["d"]),float(z["f"])) for z in fac])
    if facs:
        fd=np.array([z[0].value for z in facs]); fv=np.array([z[1] for z in facs])
        idx=np.searchsorted(fd,df["date"].values.astype("datetime64[ns]").astype(np.int64),side="right")-1
        f=np.where(idx>=0,fv[np.maximum(idx,0)],fv[0])
        for c in ["open","high","low","close"]: df[c]=df[c].values/f
    df=df[(df.close>0)&(df.volume>0)].reset_index(drop=True)
    c=df.close.values; h=df.high.values; l=df.low.values; v=df.volume.values; n=len(c)
    # MACD
    dif=ema(c,12)-ema(c,26); dea=ema(dif,9); hist=2*(dif-dea)
    # RSI Wilder
    def rsi(nn):
        d=np.diff(c,prepend=c[0]); up=np.maximum(d,0); dn=np.maximum(-d,0)
        au=pd.Series(up).ewm(alpha=1/nn,adjust=False).mean().values
        ad=pd.Series(dn).ewm(alpha=1/nn,adjust=False).mean().values
        return 100-100/(1+au/np.maximum(ad,1e-12))
    rsi6,rsi14=rsi(6),rsi(14)
    # KDJ 9,3,3 (China convention: K=2/3 prev+1/3 RSV)
    ll=pd.Series(l).rolling(9).min().values; hh=pd.Series(h).rolling(9).max().values
    rsv=100*(c-ll)/np.maximum(hh-ll,1e-12)
    K=np.full(n,np.nan); D=np.full(n,np.nan); k=d_=50.0
    for i in range(n):
        if np.isnan(rsv[i]): continue
        k=2/3*k+1/3*rsv[i]; d_=2/3*d_+1/3*k; K[i]=k; D[i]=d_
    J=3*K-2*D
    ma5,ma10,ma20,ma60=sma(c,5),sma(c,10),sma(c,20),sma(c,60)
    sd20=pd.Series(c).rolling(20).std(ddof=0).values
    pctb=(c-(ma20-2*sd20))/np.maximum(4*sd20,1e-12)
    bw=4*sd20/np.maximum(ma20,1e-12)
    tp=(h+l+c)/3; tpma=sma(tp,20); md=pd.Series(tp).rolling(20).apply(lambda a: np.mean(np.abs(a-a.mean())),raw=True).values
    cci=(tp-tpma)/np.maximum(0.015*md,1e-12)
    hh14=pd.Series(h).rolling(14).max().values; ll14=pd.Series(l).rolling(14).min().values
    wr=-100*(hh14-c)/np.maximum(hh14-ll14,1e-12)  # -100..0
    # ADX14 Wilder simplified
    pc=np.roll(c,1); pc[0]=c[0]; ph=np.roll(h,1); pl=np.roll(l,1)
    tr=np.maximum(h-l,np.maximum(np.abs(h-pc),np.abs(l-pc)))
    pdm=np.where((h-ph)>(pl-l),np.maximum(h-ph,0),0); mdm=np.where((pl-l)>(h-ph),np.maximum(pl-l,0),0)
    def wsm(a,nn=14): return pd.Series(a).ewm(alpha=1/nn,adjust=False).mean().values
    atr=wsm(tr); pdi=100*wsm(pdm)/np.maximum(atr,1e-12); mdi=100*wsm(mdm)/np.maximum(atr,1e-12)
    dx=100*np.abs(pdi-mdi)/np.maximum(pdi+mdi,1e-12); adx=wsm(dx)
    obv=np.cumsum(np.sign(np.diff(c,prepend=c[0]))*v)
    rows=[]
    for d in ds:
        if d>=n: continue
        golden5 = int(np.any((dif[max(0,d-4):d+1]>dea[max(0,d-4):d+1]) &
                             (np.roll(dif,1)[max(0,d-4):d+1]<=np.roll(dea,1)[max(0,d-4):d+1]))) if d>=1 else 0
        kdj_g5 = int(np.any((K[max(0,d-4):d+1]>D[max(0,d-4):d+1]) &
                            (np.roll(K,1)[max(0,d-4):d+1]<=np.roll(D,1)[max(0,d-4):d+1]))) if d>=1 else 0
        rows.append(dict(sym=sym,d=int(d),close_chk=float(c[d]),
            macd_dif_pct=dif[d]/c[d]*100, macd_hist_pct=hist[d]/c[d]*100,
            macd_above0=int(dif[d]>0), macd_golden5=golden5,
            macd_hist_expand=int(hist[d]>hist[d-1]) if d>=1 else 0,
            rsi6=rsi6[d], rsi14=rsi14[d], kdj_k=K[d], kdj_d=D[d], kdj_j=J[d], kdj_golden5=kdj_g5,
            ma_align=int(ma5[d]>ma10[d])+int(ma10[d]>ma20[d])+int(ma20[d]>ma60[d]),
            dist_ma5=c[d]/ma5[d]-1, dist_ma10=c[d]/ma10[d]-1,
            ma20_slope5=ma20[d]/ma20[d-5]-1 if d>=5 else np.nan,
            ma60_slope5=ma60[d]/ma60[d-5]-1 if d>=5 else np.nan,
            boll_pctb=pctb[d], boll_bw=bw[d], boll_above_upper=int(c[d]>ma20[d]+2*sd20[d]),
            cci20=cci[d], wr14=wr[d], bias20=c[d]/ma20[d]-1, adx14=adx[d],
            pdi_mdi=pdi[d]-mdi[d], atr_pct=atr[d]/c[d],
            obv_slope20=(obv[d]-obv[d-20])/np.maximum(pd.Series(v).rolling(20).mean().values[d]*20,1) if d>=20 else np.nan))
    return rows

if __name__=="__main__":
    with Pool(4) as pool:
        out=[]
        for i,rows in enumerate(pool.imap_unordered(work,list(need.items()),chunksize=20)):
            out+=rows
            if i%1000==0: print(i,len(out),flush=True)
    ta=pd.DataFrame(out)
    x=x.merge(ta,on=["sym","d"],how="left")
    print("merged",x.shape,"ta missing",x.macd_dif_pct.isna().sum(),
          "close max rel err",np.nanmax(np.abs(x.close_chk/x.close-1)))
    x.to_csv(os.path.join(BASE,"platform_ta_trades.csv"),index=False)

    def stats(q):
        q17=q[q.year>=2017]
        return dict(n=len(q),p_pos=(q.fwd20>0).mean() if len(q) else np.nan,
            p10=(q.mfe20>=.10).mean() if len(q) else np.nan,
            p20=(q.mfe20>=.20).mean() if len(q) else np.nan,
            fwd=q.fwd20.mean(),excess=q.excess20.mean(),R=q.r_b20_net.mean(),
            Rwin=(q.r_b20_net>0).mean() if len(q) else np.nan,
            n17=len(q17),p17=(q17.fwd20>0).mean() if len(q17) else np.nan,
            R17=q17.r_b20_net.mean() if len(q17) else np.nan)
    CONT=[("MACD DIF/价%","macd_dif_pct"),("MACD柱/价%","macd_hist_pct"),
          ("RSI6","rsi6"),("RSI14","rsi14"),("KDJ-K","kdj_k"),("KDJ-J","kdj_j"),
          ("距MA5","dist_ma5"),("MA20斜率5日","ma20_slope5"),("MA60斜率5日","ma60_slope5"),
          ("布林%B","boll_pctb"),("布林带宽","boll_bw"),("CCI20","cci20"),
          ("威廉WR14","wr14"),("BIAS20乖离","bias20"),("ADX14","adx14"),("ATR%","atr_pct")]
    BIN=[("MACD DIF>0","macd_above0"),("MACD近5日金叉","macd_golden5"),
         ("MACD柱扩张","macd_hist_expand"),("KDJ近5日金叉","kdj_golden5"),
         ("均线多头排列数0-3","ma_align"),("收盘破布林上轨","boll_above_upper")]
    rows=[]; panels={}
    for title,col in CONT:
        qs=x[col].quantile([0,.2,.4,.6,.8,1]).values; qs[0]-=1e-9; qs[-1]+=1e-9
        cats=pd.cut(x[col],bins=np.unique(qs),labels=["Q1低","Q2","Q3","Q4","Q5高"][:len(np.unique(qs))-1])
        panels[title]=[]
        for lab in cats.cat.categories:
            d=dict(indicator=title,bin=lab,scope="全样本",**stats(x[cats==lab])); rows.append(d); panels[title].append(d)
        # env-controlled: within S and C, top vs bottom tercile (tercile cut within tier)
        for env in ["S","C"]:
            sub=x[x.env==env]; lo,hi=sub[col].quantile([1/3,2/3])
            for lab,q in [("低1/3",sub[sub[col]<=lo]),("中1/3",sub[(sub[col]>lo)&(sub[col]<=hi)]),("高1/3",sub[sub[col]>hi])]:
                rows.append(dict(indicator=title,bin=lab,scope=f"环境{env}内",**stats(q)))
    for title,col in BIN:
        for val in sorted(x[col].dropna().unique()):
            rows.append(dict(indicator=title,bin=str(int(val)),scope="全样本",**stats(x[x[col]==val])))
            for env in ["S","C"]:
                rows.append(dict(indicator=title,bin=str(int(val)),scope=f"环境{env}内",**stats(x[(x.env==env)&(x[col]==val)])))
    # classic textbook zones
    ZONES=[("RSI14超买>70",x.rsi14>70),("RSI14 50-70",x.rsi14.between(50,70)),("RSI14<50",x.rsi14<50),
           ("KDJ-J>100",x.kdj_j>100),("KDJ-J 50-100",x.kdj_j.between(50,100)),("KDJ-J<50",x.kdj_j<50),
           ("CCI>100",x.cci20>100),("CCI 0-100",x.cci20.between(0,100)),("CCI<0",x.cci20<0),
           ("布林%B>1破上轨",x.boll_pctb>1),("布林%B .8-1",x.boll_pctb.between(.8,1)),("布林%B<.8",x.boll_pctb<.8),
           ("ADX>25强趋势",x.adx14>25),("ADX 20-25",x.adx14.between(20,25)),("ADX<20",x.adx14<20)]
    for lab,mask in ZONES:
        rows.append(dict(indicator="经典区间",bin=lab,scope="全样本",**stats(x[mask])))
        for env in ["S","C"]:
            rows.append(dict(indicator="经典区间",bin=lab,scope=f"环境{env}内",**stats(x[mask&(x.env==env)])))
    out=pd.DataFrame(rows); out.to_csv(os.path.join(BASE,"platform_ta_stats.csv"),index=False)

    # OLS controlling env + ret20_pre + vol_r + width; standardized TA; cluster by date
    import statsmodels.api as sm
    reg=[]
    for title,col in CONT+[("均线排列数","ma_align")]:
        d=x.dropna(subset=[col,"fwd20","r_b20_net"]).copy()
        d["z"]=(d[col]-d[col].mean())/d[col].std()
        X=pd.get_dummies(d.env,prefix="env",drop_first=True).astype(float)
        X["ret20_pre"]=d.ret20_pre; X["vol_r"]=d.vol_r; X["width"]=d.width; X["z"]=d.z
        X=sm.add_constant(X)
        for yname in ["fwd20","r_b20_net"]:
            res=sm.OLS(d[yname],X).fit(cov_type="cluster",cov_kwds={"groups":d.date})
            reg.append(dict(indicator=title,y=yname,coef_per_sd=res.params["z"],t=res.tvalues["z"],p=res.pvalues["z"],n=len(d)))
    reg=pd.DataFrame(reg); reg.to_csv(os.path.join(BASE,"platform_ta_regression.csv"),index=False)
    print(reg.to_string(index=False))

    # Chart 12 panels quintiles
    titles=list(panels)[:12]
    fig,axes=plt.subplots(3,4,figsize=(20,13.5))
    base=stats(x)
    fig.suptitle(f"平台站稳跟随：传统指标(MACD/RSI/KDJ/均线/布林等)有没有增益？\n形态本身 n={base['n']:,} 20日为正{base['p_pos']:.1%} 摸+10% {base['p10']:.1%} R{base['R']:+.2f}｜各指标五分位 Q1低→Q5高",
                 fontsize=15,fontweight="bold",y=.985)
    for ax,title in zip(axes.flat,titles):
        ds=panels[title]; pos=np.arange(len(ds))
        p1=[d["p_pos"]*100 for d in ds]; p2=[d["p10"]*100 for d in ds]
        ax.bar(pos-.2,p1,width=.4,color="#c0392b",label="20日收盘>0")
        ax.bar(pos+.2,p2,width=.4,color="#2471a3",label="摸+10%")
        for i,d in enumerate(ds):
            ax.text(i-.2,p1[i]+1.2,f"{p1[i]:.0f}",ha="center",fontsize=8,color="#c0392b")
            ax.text(i+.2,p2[i]+1.2,f"{p2[i]:.0f}",ha="center",fontsize=8,color="#2471a3")
        ax.axhline(base["p_pos"]*100,color="#c0392b",ls="--",lw=.9,alpha=.7)
        ax.axhline(base["p10"]*100,color="#2471a3",ls=":",lw=.9,alpha=.7)
        ax.set_xticks(pos); ax.set_xticklabels([f"{d['bin']}\nn={d['n']:,}\nR{d['R']:+.2f}" for d in ds],fontsize=8.5)
        ax.set_title(title,fontsize=11,fontweight="bold"); ax.set_ylim(0,88); ax.grid(axis="y",alpha=.25)
    axes.flat[0].legend(fontsize=9,loc="upper left")
    fig.text(.01,.005,"口径：冻结v2候选9,830笔，指标触发日收盘算（前复权），次日开盘买；R=pivot止损+15%移动止盈+20日到期扣0.30%。"
             "五分位是全样本未控制环境——环境尾风会污染读数，控制环境后的三分位与回归见platform_ta.md。样本内分层。",fontsize=9.5,color="#444")
    plt.tight_layout(rect=[0,.025,1,.94]); fig.savefig(os.path.join(BASE,"platform_ta.png"),dpi=150); plt.close(fig)
    print("done",out.shape)
