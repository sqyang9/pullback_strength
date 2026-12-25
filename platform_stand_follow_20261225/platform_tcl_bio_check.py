#!/usr/bin/env python3
"""检验: 平台突破站稳v2筛选是否筛到 TCL智家002668 / 生物股份600201。
口径: t0首次收盘>前60日高pivot, box60<=30%, ret60<=20%, nlim20<2;
age5-9, width=(close-pivot)/close in [4%,6%), 从未收破pivot; 次日开盘买点。
数据: 本地前复权日线至2026-12-24 + daily/2026-12-24/market.csv。"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = ["Noto Serif CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "daily"))
import signals as S

mkt = pd.read_csv(os.path.join(BASE, "daily/2026-12-24/market.csv"), parse_dates=["date"])
mkt["mkt_ret20"] = mkt.idx / mkt.idx.shift(20) - 1
mkt = mkt.set_index("date")

def env_grade(breadth, mret20):
    if breadth > 0.9 or (breadth > 0.8 and mret20 > 0.10): return "S尾风"
    if breadth > 0.8: return "A"
    if breadth <= 0.6 and mret20 > 0.05: return "B低breadth反弹(公式)"
    return "C"

def analyze(sym, name, t0_date):
    raw, fac = S.load_raw(os.path.join(BASE, "data", sym + ".pkl"))
    df = S.qfq_df(raw, fac, 200).reset_index(drop=True)
    o,h,l,c,v = (df[k].values.astype(float) for k in ["open","high","low","close","volume"])
    dates = df.date.values
    t0 = int(np.where(dates == np.datetime64(t0_date))[0][0])
    pivot = float(pd.Series(h).shift(1).rolling(60).max().values[t0])
    box60 = h[t0-60:t0].max()/l[t0-60:t0].min()-1
    ret60 = c[t0]/c[t0-60]-1
    rets = np.zeros(len(df)); rets[1:] = c[1:]/c[:-1]-1
    nlim20 = pd.Series((rets>0.095).astype(float)).rolling(20).sum().values[t0]
    vol_base = v[t0-20:t0].mean()
    rows, trigger = [], None
    for age in range(0, 14):
        d = t0 + age
        if d >= len(df): break
        w = (c[d]-pivot)/c[d]
        never_below = bool(np.all(c[t0:d+1] > pivot))
        vol_r = v[d-2:d+1].mean()/vol_base
        ret20 = c[d]/c[d-20]-1
        amt20 = np.mean(c[d-19:d+1]*v[d-19:d+1])
        min_w = min((c[t0:d+1]-pivot)/c[t0:d+1])
        dt = pd.Timestamp(dates[d])
        breadth = float(mkt.loc[dt, "breadth60"]); mret = float(mkt.loc[dt, "mkt_ret20"])
        checklist = int(ret20>=0.15)+int(0.95<=vol_r<=2.0)+int(min_w>=0.02)+int(amt20<=1.15e8)+int(ret60<=0.10)
        anchor_ok = box60<=0.30 and ret60<=0.20 and nlim20<2
        hit = bool(anchor_ok and 5<=age<=9 and 0.04<=w<0.06 and never_below)
        if hit and trigger is None: trigger = d
        rows.append(dict(sym=sym,name=name,date=dt.date(),age=age,close=round(c[d],2),
            width_pct=round(w*100,2),never_below=never_below,vol_r=round(vol_r,3),
            ret20_pct=round(ret20*100,2),rs20_pp=round((ret20-mret)*100,2),
            min_width_pct=round(min_w*100,2),amt20_yi=round(amt20/1e8,3),
            breadth60=round(breadth,3),mkt_ret20_pct=round(mret*100,2),
            env=env_grade(breadth,mret),checklist=checklist,hit=hit))
    info = dict(sym=sym,name=name,t0=t0,t0_date=t0_date,pivot=pivot,close_t0=float(c[t0]),
                box60=float(box60),ret60=float(ret60),nlim20=float(nlim20),trigger=trigger,df=df)
    if trigger is not None and trigger+1 < len(df):
        info["buy_date"] = str(pd.Timestamp(dates[trigger+1]).date())
        info["buy_open"] = float(o[trigger+1])
        info["entry_width"] = float((o[trigger+1]-pivot)/o[trigger+1])
    return info, pd.DataFrame(rows)

tcl, tcl_rows = analyze("sz002668", "TCL智家", "2026-12-07")
bio, bio_rows = analyze("sh600201", "生物股份", "2026-12-17")
allrows = pd.concat([tcl_rows, bio_rows], ignore_index=True)
allrows.to_csv(os.path.join(BASE, "platform_tcl_bio_check.csv"), index=False)
for info, rows in [(tcl,tcl_rows),(bio,bio_rows)]:
    print(info["name"], {k:info[k] for k in ["t0_date","pivot","close_t0","box60","ret60","nlim20","trigger"] if k in info},
          info.get("buy_date"), info.get("buy_open"), info.get("entry_width"))
    print(rows[rows.age.between(0,13)].to_string(index=False))

# ---- K线图: 两只各100日, 标t0/触发/买点/pivot/宽度带 ----
fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=False)
for ax, info, rows, verdict in [
    (axes[0], tcl, tcl_rows, "筛到✓ 触发2026-12-14(age5) 次日开盘10.09买点 | 环境C级只记账不做"),
    (axes[1], bio, bio_rows, "没筛到✗ ret60=23.8%>20%锚点不合格 + age5宽度7.3%跑出4-6%带"),
]:
    df = info["df"]; t0 = info["t0"]; piv = info["pivot"]
    lo, hi = max(0, t0-80), min(len(df), t0+14)
    sub = df.iloc[lo:hi].reset_index(drop=True)
    for i, r in sub.iterrows():
        col = "#c0392b" if r.close >= r.open else "#1e8449"
        ax.plot([i,i],[r.low,r.high],color=col,lw=1)
        ax.add_patch(plt.Rectangle((i-0.35,min(r.open,r.close)),0.7,abs(r.close-r.open) or 0.01,color=col))
    ax.axhline(piv,color="#2471a3",ls="--",lw=1.4,label=f"pivot/结构失效 {piv:.2f}")
    # width 4-6% band: close in [piv/0.96, piv/0.94)
    ax.axhspan(piv/0.96, piv/0.94, color="#f9e79f", alpha=0.55, label="宽度4-6%带(收盘落入才触发)")
    def mark(idx, y, txt, col):
        x = idx-lo
        if 0 <= x < len(sub):
            ax.annotate(txt,(x,y),textcoords="offset points",xytext=(0,14),ha="center",
                        fontsize=10,color=col,weight="bold",
                        arrowprops=dict(arrowstyle="->",color=col))
    mark(t0, df.close[t0], f"t0突破 {info['t0_date']}\n收{info['close_t0']:.2f}", "#7d3c98")
    if info["trigger"] is not None:
        d = info["trigger"]
        mark(d, df.close[d], f"触发 {pd.Timestamp(df.date[d]).date()} age{d-t0}\n收{df.close[d]:.2f} 宽{(df.close[d]-piv)/df.close[d]*100:.1f}%", "#c0392b")
        mark(d+1, df.open[d+1], f"买点次日开 {info['buy_open']:.2f}", "#b7950b")
    else:
        d = t0+5
        if d < len(df):
            mark(d, df.close[d], f"age5 {pd.Timestamp(df.date[d]).date()} 收{df.close[d]:.2f}\n宽{(df.close[d]-piv)/df.close[d]*100:.1f}% 带外", "#c0392b")
    ax.set_title(f"{info['name']} {info['sym'][2:]}  box60={info['box60']*100:.1f}% ret60={info['ret60']*100:.1f}%  {verdict}", fontsize=12, loc="left")
    ax.grid(alpha=0.25); ax.legend(fontsize=9, loc="upper left")
    ticks = range(0, len(sub), 10)
    ax.set_xticks(list(ticks)); ax.set_xticklabels([str(sub.date[i].date())[5:] for i in ticks], fontsize=9)
fig.suptitle("平台突破站稳v2筛选检验: TCL智家 vs 生物股份 (数据至2026-12-24收盘, 前复权)", fontsize=14, weight="bold")
fig.tight_layout(rect=[0,0,1,0.96])
fig.savefig(os.path.join(BASE,"platform_tcl_bio_check.png"), dpi=150)
print("saved png/csv")
