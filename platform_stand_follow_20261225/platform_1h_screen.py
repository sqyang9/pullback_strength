#!/usr/bin/env python3
"""平台站稳扩大到1h筛(防过拟合版) + 筛后缩窄。
预先写死两种缩放, 两种都报, 不挑好的:
 A 时间等价(主): pivot/box/ret=240根1h(60日), age20-36根(5-9日), width4-6%, 从未收破pivot
 B 根数等价(敏感性): pivot/box/ret=60根1h(15日), age5-9根, width4-6%, 从未收破pivot
 共同门槛不变: box<=30%, ret<=20% (按各自窗口), 近20日涨停<2按日线口径在锚点日判定不另造1h版。
缩窄规则(筛后): 1h只许在日线已合格锚点内提前/细化买点时点, 不许复活日线不合格锚点
 (如生物股份ret60=23.8%>20%); 环境门/清单仍用日线, C级只记账。1h触发不单独构成买入资格。
数据: 新浪公开1h K线 scale=60 datalen=1023 (未复权, 窗口内与日线收盘核对一致), 至2026-12-25 15:00。
检验对象: TCL智家002668 / 生物股份600201, 2026-11-01后锚点。"""
import os, json, urllib.request
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
plt.rcParams["font.family"] = ["Noto Serif CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BASE = os.path.dirname(os.path.abspath(__file__))
HDR = {"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"}

def fetch_1h(sym):
    cache = os.path.join(BASE, f"platform_1h_{sym}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=["day"])
    url = (f"https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
           f"CN_MarketData.getKLineData?symbol={sym}&scale=60&ma=no&datalen=1023")
    req = urllib.request.Request(url, headers=HDR)
    data = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore"))
    df = pd.DataFrame(data)
    df["day"] = pd.to_datetime(df["day"])
    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)
    df.to_csv(cache, index=False)
    return df

def screen(df, N, age_lo, age_hi, since="2026-11-01"):
    o,h,l,c = (df[k].values.astype(float) for k in ["open","high","low","close"])
    dates = df.day.values
    P = pd.Series(h).shift(1).rolling(N).max().values
    anchors = []
    for t0 in range(N+1, len(df)):
        if dates[t0] < np.datetime64(since): continue
        if not (c[t0] > P[t0] and c[t0-1] <= P[t0-1]): continue
        box = h[t0-N:t0].max()/l[t0-N:t0].min()-1
        ret = c[t0]/c[t0-N]-1
        piv = float(P[t0])
        trig = None
        for age in range(age_lo, age_hi+1):
            d = t0+age
            if d >= len(df): break
            w = (c[d]-piv)/c[d]
            if box<=0.30 and ret<=0.20 and 0.04<=w<0.06 and np.all(c[t0:d+1]>piv):
                trig = d; break
        anchors.append(dict(t0_time=str(pd.Timestamp(dates[t0])), pivot=round(piv,2),
            close_t0=round(float(c[t0]),2), box_pct=round(box*100,1), ret_pct=round(ret*100,1),
            anchor_ok=bool(box<=0.30 and ret<=0.20),
            trigger_time=str(pd.Timestamp(dates[trig])) if trig else "",
            trigger_age_bars=(trig-t0) if trig else "",
            trigger_close=round(float(c[trig]),2) if trig else "",
            trigger_width_pct=round((c[trig]-piv)/c[trig]*100,2) if trig else "",
            buy_time=str(pd.Timestamp(dates[trig+1])) if trig and trig+1<len(df) else "",
            buy_open=round(float(o[trig+1]),2) if trig and trig+1<len(df) else ""))
    return pd.DataFrame(anchors)

results = {}
for sym, name in [("sz002668","TCL智家"), ("sh600201","生物股份")]:
    df = fetch_1h(sym)
    print(name, sym, len(df), df.day.min(), df.day.max(),
          "12-24收", df[df.day.dt.date.astype(str)=="2026-12-24"].close.tolist())
    for label, N, lo, hi in [("A时间等价240根",240,20,36), ("B根数等价60根",60,5,9)]:
        a = screen(df, N, lo, hi)
        a.insert(0,"name",name); a.insert(1,"scale",label)
        results[(name,label)] = (df,a)
        print(f"\n== {name} {label} 锚点{len(a)} 触发{a.trigger_time.ne('').sum()} ==")
        print(a.to_string(index=False) if len(a) else "无锚点")
pd.concat([a for _,a in results.values()], ignore_index=True).to_csv(
    os.path.join(BASE,"platform_1h_screen.csv"), index=False)

# 图: 1h K线近~60日, 标A/B首次触发(12月锚点)
fig, axes = plt.subplots(2,1,figsize=(14,9))
for ax,(sym,name) in zip(axes,[("sz002668","TCL智家002668"),("sh600201","生物股份600201")]):
    df = fetch_1h(sym)
    sub = df[df.day>="2026-10-20"].reset_index(drop=True)
    for i,r in sub.iterrows():
        col = "#c0392b" if r.close>=r.open else "#1e8449"
        ax.plot([i,i],[r.low,r.high],color=col,lw=0.7)
        ax.add_patch(plt.Rectangle((i-0.35,min(r.open,r.close)),0.7,abs(r.close-r.open) or 0.01,color=col))
    for label,col in [("A时间等价240根","#c0392b"),("B根数等价60根","#7d3c98")]:
        a = results[(name[:4] if False else ("TCL智家" if "TCL" in name else "生物股份"),label)][1]
        hit = a[a.trigger_time!=""]
        # 只标12月锚点的首次触发, 避免满图箭头
        hit = hit[hit.t0_time>="2026-12-01"]
        if len(hit):
            r = hit.iloc[0]
            x = sub.index[sub.day==pd.Timestamp(r.trigger_time)]
            if len(x):
                ax.annotate(f"{label[0]}触发 {r.trigger_time[5:16]}\n收{r.trigger_close} 宽{r.trigger_width_pct}%",
                    (x[0],r.trigger_close),textcoords="offset points",xytext=(0,16),ha="center",
                    fontsize=10,color=col,weight="bold",arrowprops=dict(arrowstyle="->",color=col))
                ax.axhline(r.pivot,color=col,ls="--",lw=1,alpha=0.7)
    ax.set_title(f"{name} 1hK线(2026-10-20起) A=240根时间等价 B=60根根数等价, 只标12月锚点首次触发",fontsize=12,loc="left")
    ax.grid(alpha=0.25)
    ticks=list(range(0,len(sub),40))
    ax.set_xticks(ticks); ax.set_xticklabels([str(sub.day[i].date())[5:] for i in ticks],fontsize=9)
fig.suptitle("平台站稳扩大1h筛: 两种预定缩放都报, 筛后缩窄=1h不复活日线不合格锚点",fontsize=14,weight="bold")
fig.tight_layout(rect=[0,0,1,0.96])
fig.savefig(os.path.join(BASE,"platform_1h_screen.png"),dpi=150)
print("saved")
