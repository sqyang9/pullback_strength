#!/usr/bin/env python3
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for _f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    fm.fontManager.addfont(_f)
plt.rcParams["font.family"] = fm.FontProperties(
    fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
plt.rcParams["axes.unicode_minus"] = False
BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "platform_narrow_stop_stats.csv"))
def g(lab): return df[df.label == lab]
m, rnd, A, C = g("形态全期"), g("随机对照"), g("形态A级"), g("形态C级")
x = m.stop.values * 100
RED, GREY, BLUE, GREEN, ORANGE = "#c0392b", "#7f8c8d", "#2471a3", "#1e8449", "#ca6f1e"

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("平台站稳 + 窄止损：30–40%概率大空间，成立吗？\n"
             "n=9,795，买点后20日，T+1后才可卖，先到目标还是先止损",
             fontsize=16, fontweight="bold")

ax = axes[0, 0]
ax.axhspan(30, 40, color=ORANGE, alpha=.15, label="所问的30–40%区间")
for col, c, lab in [("p10%before", GREEN, "先摸+10%"), ("p15%before", BLUE, "先摸+15%"),
                    ("p20%before", RED, "先摸+20%")]:
    ax.plot(x, m[col]*100, "o-", color=c, lw=2.4, label=lab)
    for xi, yi in zip(x, m[col]*100):
        if xi in (2, 3, 5, 10):
            ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8.5, color=c)
ax.axhline(18.2, color=RED, ls=":", lw=1.4)
ax.text(10.1, 18.2, "无止损摸+20%\n天花板18.2%", color=RED, fontsize=8.5, va="center")
ax.axvline(4.85, color=GREY, ls="--", lw=1.2)
ax.text(4.9, 44, "pivot止损\n中位4.85%", color=GREY, fontsize=8.5)
ax.set_xlabel("止损距离 %（相对买入价）"); ax.set_ylabel("先摸到目标的比例 %")
ax.set_title("① +20%大空间进不了30–40%：3%止损只剩12.1%，5%也只有15.4%", fontsize=12)
ax.set_ylim(0, 48); ax.set_xlim(1.7, 11.6); ax.legend(fontsize=9); ax.grid(alpha=.25)

ax = axes[0, 1]
ax.plot(x, m.p_stop*100, "o-", color=RED, lw=2.4, label="被止损率")
ax.plot(x, m.wash20_of_eventual*100, "o-", color=ORANGE, lw=2.4,
        label="本可摸+20%的赢家被洗掉占比")
ax.plot(x, m.wash20_all*100, "o-", color=BLUE, lw=2.0, label="洗掉的赢家占全部交易")
for s in (2, 3, 5):
    r = m[np.isclose(m.stop, s/100)].iloc[0]
    ax.annotate(f"止损{r.p_stop*100:.0f}%", (s, r.p_stop*100), textcoords="offset points",
                xytext=(0, 7), ha="center", fontsize=9, color=RED)
    ax.annotate(f"洗掉{r.wash20_of_eventual*100:.0f}%赢家", (s, r.wash20_of_eventual*100),
                textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9, color=ORANGE)
ax.set_xlabel("止损距离 %"); ax.set_ylabel("比例 %")
ax.set_title("② 窄止损代价：3%止损71%出局，洗掉1/3本可+20%的赢家", fontsize=12)
ax.set_ylim(0, 92); ax.legend(fontsize=9); ax.grid(alpha=.25)

ax = axes[1, 0]
w = 0.38
ax.bar(x - w/2, m.exp_R, width=w, color=RED, alpha=.8, label="形态 期望R")
ax.bar(x + w/2, rnd.exp_R, width=w, color=GREY, alpha=.8, label="随机对照 期望R")
ax2 = ax.twinx()
ax2.plot(x, m.avg_ret*100, "o-", color=BLUE, lw=2.4, label="形态每笔平均收益%（扣0.30%摩擦）")
for xi, yi in zip(x, m.exp_R):
    ax.annotate(f"{yi:+.2f}", (xi - w/2, yi), textcoords="offset points", xytext=(0, 4),
                ha="center", fontsize=8, color=RED)
ax.axhline(0, color="k", lw=.8)
ax.set_xlabel("止损距离 %（目标+20% / 止损 / 20日到期收盘）"); ax.set_ylabel("期望R（每单位止损风险）")
ax2.set_ylabel("每笔平均收益 %", color=BLUE); ax2.tick_params(axis="y", labelcolor=BLUE)
ax.set_title("③ 窄止损抬高R、压低每笔收益：2%止损+0.38R但每笔只+0.75%、胜率19%", fontsize=12)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="upper right"); ax.grid(alpha=.25, axis="y")

ax = axes[1, 1]
ax.axhspan(30, 40, color=ORANGE, alpha=.15)
ax.plot(x, m.p2R*100, "o-", color=GREEN, lw=2.4, label="先摸2R（3%止损→+6%）")
ax.plot(x, m.p3R*100, "o-", color=BLUE, lw=2.4, label="先摸3R（3%止损→+9%）")
ax.plot(x, A["p20%before"]*100, "o-", color=RED, lw=2.2, label="A级环境先摸+20%")
ax.plot(x, C["p20%before"]*100, "o-", color=GREY, lw=2.2, label="C级环境先摸+20%（当前）")
for col, src, c in [("p3R", m, BLUE), ("p20%before", A, RED)]:
    r = src[np.isclose(src.stop, 0.03)].iloc[0]
    ax.annotate(f"{r[col]*100:.1f}%", (3, r[col]*100), textcoords="offset points",
                xytext=(0, 7), ha="center", fontsize=9, color=c)
ax.set_xlabel("止损距离 %"); ax.set_ylabel("先摸到的比例 %")
ax.set_title("④ 30–40%只在改定义时成立：2R约38%、3R约30%，但那只是+6~9%空间", fontsize=12)
ax.set_ylim(0, 48); ax.legend(fontsize=9); ax.grid(alpha=.25)

fig.text(0.01, 0.005,
         "口径：冻结v2候选9,795笔完整20日，触发次日开盘买入；T+1后才可止损/止盈，同日双碰按止损先算（乐观口径差<0.1pp）；期望R含20日到期未触发者按收盘出、扣往返摩擦0.30%，\n"
         "止损按止损价成交（跳空滑点未计，窄止损实际更差）；洗掉=止损后20日内又摸+20%。随机=同股同年随机一天。样本内筛选，C级环境各档期望R≈0。",
         fontsize=8, color="#555555")
plt.tight_layout(rect=[0, 0.03, 1, 0.94])
out = os.path.join(BASE, "platform_narrow_stop.png")
fig.savefig(out, dpi=160)
print(out)
