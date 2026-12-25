#!/usr/bin/env python3
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
BASE=os.path.dirname(os.path.abspath(__file__))
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"]=font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
plt.rcParams["axes.unicode_minus"]=False
x=pd.read_csv(os.path.join(BASE,"platform_ta_trades.csv"),parse_dates=["date"])
out=pd.read_csv(os.path.join(BASE,"platform_ta_stats.csv"))

def ols_cluster(y,X,groups):
    X=np.asarray(X,float); y=np.asarray(y,float)
    XtX_inv=np.linalg.pinv(X.T@X); beta=XtX_inv@(X.T@y); resid=y-X@beta
    # cluster meat
    df=pd.DataFrame(X*resid[:,None]); df["g"]=groups
    S=df.groupby("g").sum().values
    meat=S.T@S; G=len(S); n,k=X.shape
    cov=XtX_inv@meat@XtX_inv*(G/(G-1))*((n-1)/(n-k))
    se=np.sqrt(np.diag(cov)); return beta,beta/se

CONT=[("MACD DIF/价%","macd_dif_pct"),("MACD柱/价%","macd_hist_pct"),("RSI6","rsi6"),("RSI14","rsi14"),
("KDJ-K","kdj_k"),("KDJ-J","kdj_j"),("距MA5","dist_ma5"),("MA20斜率5日","ma20_slope5"),("MA60斜率5日","ma60_slope5"),
("布林%B","boll_pctb"),("布林带宽","boll_bw"),("CCI20","cci20"),("威廉WR14","wr14"),("BIAS20乖离","bias20"),
("ADX14","adx14"),("ATR%","atr_pct"),("均线排列数","ma_align"),("MACD近5日金叉","macd_golden5"),("KDJ近5日金叉","kdj_golden5")]
reg=[]
for title,col in CONT:
    d=x.dropna(subset=[col,"fwd20","r_b20_net"]).copy()
    d["z"]=(d[col]-d[col].mean())/d[col].std()
    X=pd.get_dummies(d.env,prefix="env",drop_first=True).astype(float)
    X["ret20_pre"]=d.ret20_pre; X["vol_r"]=d.vol_r; X["width"]=d.width; X["z"]=d.z; X.insert(0,"const",1.0)
    for yname in ["fwd20","r_b20_net"]:
        beta,t=ols_cluster(d[yname].values,X.values,d.date.values)
        reg.append(dict(indicator=title,y=yname,coef_per_sd=beta[-1],t_cluster_date=t[-1],n=len(d)))
reg=pd.DataFrame(reg); reg.to_csv(os.path.join(BASE,"platform_ta_regression.csv"),index=False)
print(reg.to_string(index=False,float_format=lambda v:f"{v:.4f}"))

# chart from stats quintiles
titles=["MACD DIF/价%","MACD柱/价%","RSI6","RSI14","KDJ-K","KDJ-J","距MA5","MA20斜率5日","MA60斜率5日","布林%B","布林带宽","CCI20"]
base_n=len(x); bp=(x.fwd20>0).mean(); bp10=(x.mfe20>=.1).mean(); bR=x.r_b20_net.mean()
fig,axes=plt.subplots(3,4,figsize=(20,13.5))
fig.suptitle(f"平台站稳跟随：传统指标(MACD/RSI/KDJ/均线/布林等)有没有增益？\n形态本身 n={base_n:,} 20日为正{bp:.1%} 摸+10% {bp10:.1%} R{bR:+.2f}｜各指标五分位 Q1低→Q5高",
             fontsize=15,fontweight="bold",y=.985)
for ax,title in zip(axes.flat,titles):
    ds=out[(out.indicator==title)&(out.scope=="全样本")]
    pos=np.arange(len(ds)); p1=ds.p_pos.values*100; p2=ds.p10.values*100
    ax.bar(pos-.2,p1,width=.4,color="#c0392b",label="20日收盘>0")
    ax.bar(pos+.2,p2,width=.4,color="#2471a3",label="摸+10%")
    for i in range(len(ds)):
        ax.text(i-.2,p1[i]+1.2,f"{p1[i]:.0f}",ha="center",fontsize=8,color="#c0392b")
        ax.text(i+.2,p2[i]+1.2,f"{p2[i]:.0f}",ha="center",fontsize=8,color="#2471a3")
    ax.axhline(bp*100,color="#c0392b",ls="--",lw=.9,alpha=.7); ax.axhline(bp10*100,color="#2471a3",ls=":",lw=.9,alpha=.7)
    ax.set_xticks(pos); ax.set_xticklabels([f"{r.bin}\nn={int(r.n):,}\nR{r.R:+.2f}" for r in ds.itertuples()],fontsize=8.5)
    ax.set_title(title,fontsize=11,fontweight="bold"); ax.set_ylim(0,88); ax.grid(axis="y",alpha=.25)
axes.flat[0].legend(fontsize=9,loc="upper left")
fig.text(.01,.005,"口径：冻结v2候选9,830笔，指标触发日收盘算（前复权），次日开盘买；R=pivot止损+15%移动止盈+20日到期扣0.30%。"
         "五分位未控制环境，尾风会污染读数；控制环境后的三分位与回归见platform_ta.md。样本内分层。",fontsize=9.5,color="#444")
plt.tight_layout(rect=[0,.025,1,.94]); fig.savefig(os.path.join(BASE,"platform_ta.png"),dpi=150)
print("chart done")

# summary prints for md
pd.set_option("display.width",250)
for scope in ["全样本","环境S内","环境C内"]:
    print("\n===",scope,"quintile/tercile extremes Ppos/R")
    s=out[out.scope==scope]
    for ind,g in s.groupby("indicator"):
        if len(g)>=3:
            print(ind, " | ".join(f"{r.bin}:n{int(r.n)} P{r.p_pos:.1%} P10{r.p10:.1%} R{r.R:+.2f} R17{r.R17:+.2f}" for r in g.itertuples()))
print("\nenv counts"); print(x.env.value_counts().to_dict())
print("corr with ret20_pre / breadth")
for _,col in CONT[:16]:
    print(col, round(x[col].corr(x.ret20_pre),3), round(x[col].corr(x.breadth60),3), "median",round(x[col].median(),4))
