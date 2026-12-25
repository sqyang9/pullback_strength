#!/usr/bin/env python3
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import matplotlib.font_manager as fm
for _f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    fm.fontManager.addfont(_f)
plt.rcParams["font.family"] = fm.FontProperties(
    fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
plt.rcParams["axes.unicode_minus"] = False
BASE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(BASE, "platform_forward20_paths.npz"))
P, H, RP, RH = z["P"], z["H"], z["RP"], z["RH"]
curve = pd.read_csv(os.path.join(BASE, "platform_forward20_curve.csv"))
stats = pd.read_csv(os.path.join(BASE, "platform_forward20_stats.csv"))
days = curve.day.values
RED, GREY, BLUE = "#c0392b", "#7f8c8d", "#2471a3"

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("平台突破后站稳跟随：买点后20日空间（不看止损）\n"
             "形态 n=9,795（完整20日） vs 随机对照：同股同年随机一天 n=9,795",
             fontsize=16, fontweight="bold")

ax = axes[0, 0]
ax.fill_between(days, curve.cand_p10*100, curve.cand_p90*100, color=RED, alpha=.10, label="形态 10–90分位")
ax.fill_between(days, curve.cand_p25*100, curve.cand_p75*100, color=RED, alpha=.22, label="形态 25–75分位")
ax.plot(days, curve.cand_mean*100, color=RED, lw=2.5, label=f"形态均值（20日 {curve.cand_mean.iloc[-1]*100:+.2f}%）")
ax.plot(days, curve.cand_med*100, color=RED, lw=1.6, ls="--", label=f"形态中位（20日 {curve.cand_med.iloc[-1]*100:+.2f}%）")
ax.plot(days, curve.rand_mean*100, color=GREY, lw=2.2, label=f"随机均值（20日 {curve.rand_mean.iloc[-1]*100:+.2f}%）")
ax.plot(days, curve.rand_med*100, color=GREY, lw=1.4, ls="--", label=f"随机中位（20日 {curve.rand_med.iloc[-1]*100:+.2f}%）")
ax.axhline(0, color="k", lw=.8); ax.set_xlim(1, 20); ax.set_xticks([1,5,10,15,20])
ax.set_xlabel("买入后交易日（第1日=买入日）"); ax.set_ylabel("收盘相对买入价 %")
ax.set_title("① 20日收益曲线：均值被右尾拉起，中位只小幅为正", fontsize=12)
ax.legend(fontsize=8.5, loc="upper left"); ax.grid(alpha=.25)

ax = axes[0, 1]
ax.plot(days, curve.cand_mfe_mean*100, color=RED, lw=2.5, label=f"形态平均最大涨幅（20日 {curve.cand_mfe_mean.iloc[-1]*100:.1f}%）")
ax.plot(days, curve.cand_mfe_med*100, color=RED, lw=1.6, ls="--", label=f"形态中位最大涨幅（20日 {curve.cand_mfe_med.iloc[-1]*100:.1f}%）")
ax.plot(days, curve.rand_mfe_mean*100, color=GREY, lw=2.2, label=f"随机平均（20日 {curve.rand_mfe_mean.iloc[-1]*100:.1f}%）")
ax.plot(days, curve.rand_mfe_med*100, color=GREY, lw=1.4, ls="--", label=f"随机中位（20日 {curve.rand_mfe_med.iloc[-1]*100:.1f}%）")
for d in [5, 10, 20]:
    ax.annotate(f"{curve.cand_mfe_med.iloc[d-1]*100:.1f}%",
                (d, curve.cand_mfe_med.iloc[d-1]*100), textcoords="offset points",
                xytext=(0, 7), ha="center", fontsize=9, color=RED)
ax.set_xlim(1, 20); ax.set_xticks([1,5,10,15,20])
ax.set_xlabel("买入后交易日"); ax.set_ylabel("至今最高价相对买入价 %")
ax.set_title("② 空间展开速度：中位第5日3.9%、第10日5.8%、第20日8.6%", fontsize=12)
ax.legend(fontsize=8.5, loc="upper left"); ax.grid(alpha=.25)

ax = axes[1, 0]
mfe, rmfe = H.max(1)*100, RH.max(1)*100
bins = np.arange(0, 62, 2)
ax.hist(np.clip(mfe, 0, 60), bins=bins, color=RED, alpha=.55, density=True, label="形态")
ax.hist(np.clip(rmfe, 0, 60), bins=bins, color=GREY, alpha=.55, density=True, label="随机对照")
for v, c, lab in [(np.median(mfe), RED, f"形态中位 {np.median(mfe):.1f}%"),
                  (np.median(rmfe), GREY, f"随机中位 {np.median(rmfe):.1f}%")]:
    ax.axvline(v, color=c, lw=2, ls="--"); ax.text(v+0.6, ax.get_ylim()[1]*(0.92 if c==RED else 0.82), lab, color=c, fontsize=9)
ax.set_xlabel("20日内最大涨幅 %（>60%并入最后一格）"); ax.set_ylabel("密度")
ax.set_title("③ 最大涨幅分布：整体右移，右尾更厚", fontsize=12)
ax.legend(fontsize=9); ax.grid(alpha=.25)

ax = axes[1, 1]
xs = np.linspace(0, 40, 161)
ax.plot(xs, [(mfe >= x).mean()*100 for x in xs], color=RED, lw=2.5, label="形态")
ax.plot(xs, [(rmfe >= x).mean()*100 for x in xs], color=GREY, lw=2.2, label="随机对照")
for x in [5, 10, 15, 20, 30]:
    p1, p0 = (mfe >= x).mean()*100, (rmfe >= x).mean()*100
    ax.plot([x], [p1], "o", color=RED, ms=5)
    ax.annotate(f"≥{x}%: {p1:.1f}% vs {p0:.1f}%", (x, p1),
                textcoords="offset points", xytext=(6, 6), fontsize=9, color=RED)
ax.set_xlabel("20日内最大涨幅门槛 %"); ax.set_ylabel("达到该空间的比例 %")
ax.set_title("④ 有多少空间可摸：摸到+10% 43.8% vs 随机34.5%", fontsize=12)
ax.legend(fontsize=9); ax.grid(alpha=.25); ax.set_xlim(0, 40); ax.set_ylim(0, 105)

fig.text(0.01, 0.005,
         "口径：冻结v2（突破60日高、box60≤30%、ret60≤20%、age5–9、宽4–6%、从未收破pivot），触发次日开盘买入；毛收益未扣费用，不设止损/止盈，"
         "最大涨幅=20日内最高价/买入价-1。随机=同一股票同一年随机挑一天（避开买点±20日、排除涨停开盘）。样本内筛选、触发扎堆，空间≠能落袋收益。",
         fontsize=8, color="#555555")
plt.tight_layout(rect=[0, 0.03, 1, 0.94])
out = os.path.join(BASE, "platform_forward20.png")
fig.savefig(out, dpi=160)
print(out)
