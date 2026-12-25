#!/usr/bin/env python3
"""Platform stand-follow: indicators beyond morphology, stratified up-probability.

Universe = frozen v2 candidate trades (9,830; first trigger, age 5-9, width 4-6%,
box60<=30%, ret60<=20%, never closed below pivot, executable next open).
All features are known at trigger close. Outcomes are next-open entry, 20 trading days.
No future function: RS uses market index return up to trigger date only.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = os.path.dirname(os.path.abspath(__file__))
for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = font_manager.FontProperties(
    fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
plt.rcParams["axes.unicode_minus"] = False

x = pd.read_csv(os.path.join(BASE, "platform_forming_5pct_candidate_trades.csv"),
                parse_dates=["date"])
m = pd.read_csv(os.path.join(BASE, "daily/2026-12-24/market.csv"),
                parse_dates=["date"]).sort_values("date")
for k in (5, 20, 60):
    m[f"mkt_ret{k}_pre"] = m.idx / m.idx.shift(k) - 1
x = x.merge(m[["date", "mkt_ret5_pre", "mkt_ret20_pre", "mkt_ret60_pre"]],
            on="date", how="left")
x["rs20"] = x.ret20_pre - x.mkt_ret20_pre
x["rs60"] = x.ret60_pre - x.mkt_ret60_pre
x["rs5"] = x.ret5_pre - x.mkt_ret5_pre

# Proposed environment tier (exploratory, in-sample; shadow-record before any freeze change)
def tier(r):
    if r.breadth60 > 0.9 or (r.breadth60 > 0.8 and r.mkt_ret20_pre > 0.10):
        return "S 尾风"
    if r.breadth60 > 0.8:
        return "A breadth>0.8其余"
    if r.breadth60 <= 0.6 and r.mkt_ret20_pre > 0.05:
        return "B 低breadth反弹"
    return "C 其余"
x["env_tier"] = x.apply(tier, axis=1)
# Stock checklist score (exploratory sorting aid, not a new definition)
x["stock_score"] = ((x.ret20_pre >= 0.15).astype(int)
                    + x.vol_r.between(0.95, 2.0).astype(int)
                    + (x.min_width_since >= 0.02).astype(int)
                    + (x.amt20 <= 115e6).astype(int)
                    + (x.ret60_pre <= 0.10).astype(int))

def stats(q):
    q17 = q[q.year >= 2017]
    return dict(
        n=len(q), dates=q.date.nunique(),
        p_fwd20_pos=(q.fwd20 > 0).mean() if len(q) else np.nan,
        p_mfe10=(q.mfe20 >= 0.10).mean() if len(q) else np.nan,
        p_mfe20=(q.mfe20 >= 0.20).mean() if len(q) else np.nan,
        fwd20_mean=q.fwd20.mean(), fwd20_med=q.fwd20.median(),
        excess20_mean=q.excess20.mean(),
        r20_mean=q.r_b20_net.mean(), r20_win=(q.r_b20_net > 0).mean(),
        n_2017=len(q17),
        p_fwd20_pos_2017=(q17.fwd20 > 0).mean() if len(q17) else np.nan,
        p_mfe10_2017=(q17.mfe20 >= 0.10).mean() if len(q17) else np.nan,
        r20_mean_2017=q17.r_b20_net.mean() if len(q17) else np.nan,
    )

# (panel title, column, bins, labels)
PANELS = [
    ("① 环境 breadth60\n站上MA60占比", "breadth60",
     [0, .5, .6, .7, .8, .9, 1.01], ["≤0.5", ".5-.6", ".6-.7", ".7-.8", ".8-.9", ">.9"]),
    ("② 环境 市场前20日涨幅\n等权指数", "mkt_ret20_pre",
     [-9, -.05, 0, .05, .10, 9], ["≤-5%", "-5-0", "0-5%", "5-10%", ">10%"]),
    ("③ 相对强度 RS20\n个股前20日-市场", "rs20",
     [-9, 0, .05, .10, .15, 9], ["≤0", "0-5pp", "5-10", "10-15", ">15pp"]),
    ("④ 量比 vol_r\n近3日/突破前20日", "vol_r",
     [0, .95, 1.2, 1.5, 2.0, 99], ["≤0.95", ".95-1.2", "1.2-1.5", "1.5-2", ">2"]),
    ("⑤ 当前宽度 width\n(收盘-pivot)/收盘", "width",
     [.039, .045, .05, .055, .061], ["4-4.5%", "4.5-5", "5-5.5", "5.5-6%"]),
    ("⑥ 站稳期最小宽度\n从未贴线程度", "min_width_since",
     [-.01, .01, .02, .03, .07], ["<1%", "1-2%", "2-3%", "≥3%"]),
    ("⑦ 站稳期最大宽度\n曾加速到多远", "max_width_since",
     [0, .05, .06, .08, .10, 9], ["≤5%", "5-6", "6-8", "8-10", ">10%"]),
    ("⑧ 个股前20日涨幅\n绝对动量", "ret20_pre",
     [0, .10, .15, .20, 9], ["≤10%", "10-15", "15-20", ">20%"]),
    ("⑨ 突破前60日涨幅\nret60(越低越未透支)", "ret60_pre",
     [-9, .05, .10, .15, .21], ["≤5%", "5-10", "10-15", "15-20%"]),
    ("⑩ 突破前箱体 box60\n60日高低幅", "box60",
     [0, .10, .15, .20, .25, .31], ["≤10%", "10-15", "15-20", "20-25", "25-30%"]),
    ("⑪ 距MA60 dist_ma60", "dist_ma60",
     [0, .10, .15, .20, 9], ["≤10%", "10-15", "15-20", ">20%"]),
    ("⑫ 成交额 amt20\n20日均额(元)", "amt20",
     [0, 32e6, 64e6, 115e6, 238e6, np.inf],
     ["≤0.32亿", ".32-.64", ".64-1.15", "1.15-2.38", ">2.38亿"]),
]

rows = []
panel_data = {}
for title, col, bins, labels in PANELS:
    cats = pd.cut(x[col], bins=bins, labels=labels)
    panel_data[title] = []
    for lab in labels:
        q = x[cats == lab]
        d = dict(indicator=title.replace("\n", " "), bin=lab, **stats(q))
        rows.append(d)
        panel_data[title].append(d)

# Extra indicators in CSV/MD (not chart panels)
EXTRA = [
    ("age 站稳天数", "age", [4, 5, 6, 7, 8, 9], ["5", "6", "7", "8", "9"]),
    ("突破日宽度 width_t0", "width_t0", [-9, .01, .03, .06, 9],
     ["≤1%", "1-3%", "3-6%", ">6%"]),
    ("TR比 tr_r", "tr_r", [0, .9, 1.1, 1.3, 9], ["≤0.9", ".9-1.1", "1.1-1.3", ">1.3"]),
    ("ATR比 atr_r", "atr_r", [0, .85, 1.0, 1.2, 9], ["≤0.85", ".85-1.0", "1.0-1.2", ">1.2"]),
    ("距MA20 dist_ma20", "dist_ma20", [-9, .03, .06, .09, 9],
     ["≤3%", "3-6%", "6-9%", ">9%"]),
    ("RS60", "rs60", [-9, -.10, 0, .05, .10, 9],
     ["≤-10pp", "-10-0", "0-5", "5-10", ">10pp"]),
    ("市场状态 mkt_state", None, None, ["strong", "range", "bear_deep"]),
    ("确认价区 zone_nonempty", None, None, ["空", "非空"]),
    ("环境联合分级 env_tier", None, None,
     ["S 尾风", "A breadth>0.8其余", "B 低breadth反弹", "C 其余"]),
    ("个股清单分 stock_score", None, None, ["0", "1", "2", "3", "4", "5", "≥4", "≤1"]),
]
for title, col, bins, labels in EXTRA:
    if col is not None:
        cats = pd.cut(x[col], bins=bins, labels=labels)
        groups = [(lab, x[cats == lab]) for lab in labels]
    elif title.startswith("市场状态"):
        groups = [(lab, x[x.mkt_state == lab]) for lab in labels]
    elif title.startswith("确认价区"):
        groups = [("空", x[~x.zone_nonempty]), ("非空", x[x.zone_nonempty])]
    elif title.startswith("环境联合"):
        groups = [(lab, x[x.env_tier == lab]) for lab in labels]
    else:
        groups = [(lab, x[x.stock_score == int(lab)]) for lab in labels[:6]]
        groups += [("≥4", x[x.stock_score >= 4]), ("≤1", x[x.stock_score <= 1])]
    for lab, q in groups:
        rows.append(dict(indicator=title, bin=lab, **stats(q)))

# Tier x score
for t in ["S 尾风", "A breadth>0.8其余", "B 低breadth反弹", "C 其余"]:
    for lab, q in [("≤1", x[(x.env_tier == t) & (x.stock_score <= 1)]),
                   ("2-3", x[(x.env_tier == t) & x.stock_score.between(2, 3)]),
                   ("≥4", x[(x.env_tier == t) & (x.stock_score >= 4)])]:
        rows.append(dict(indicator=f"环境×清单分 {t}", bin=lab, **stats(q)))

base_all, base_17 = stats(x), stats(x[x.year >= 2017])
rows.insert(0, dict(indicator="形态本身(全部)", bin="全期", **base_all))
rows.insert(1, dict(indicator="形态本身(全部)", bin="2017后",
                    **{**base_17, "n_2017": base_17["n"]}))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(BASE, "platform_indicators_stats.csv"), index=False)

# ---- Chart: 12 panels, grouped bars P(20日收盘>0) vs P(20日内摸+10%) ----
fig, axes = plt.subplots(3, 4, figsize=(20, 13.5))
fig.suptitle(
    "平台突破站稳跟随：形态之外，什么指标分层上涨概率？\n"
    f"形态本身 n={base_all['n']:,}：20日收盘为正 {base_all['p_fwd20_pos']:.1%}、"
    f"摸+10% {base_all['p_mfe10']:.1%}、摸+20% {base_all['p_mfe20']:.1%}、"
    f"20日R均值 {base_all['r20_mean']:+.2f}（胜率{base_all['r20_win']:.1%}）｜"
    f"2017后 n={base_17['n']:,}：为正 {base_17['p_fwd20_pos']:.1%}、摸+10% {base_17['p_mfe10']:.1%}、R {base_17['r20_mean']:+.2f}",
    fontsize=15, fontweight="bold", y=0.985)
for ax, (title, col, bins, labels) in zip(axes.flat, PANELS):
    ds = panel_data[title]
    pos = np.arange(len(labels))
    p1 = [d["p_fwd20_pos"] * 100 for d in ds]
    p2 = [d["p_mfe10"] * 100 for d in ds]
    ax.bar(pos - 0.2, p1, width=0.4, color="#c0392b", label="20日收盘>0")
    ax.bar(pos + 0.2, p2, width=0.4, color="#2471a3", label="20日内摸+10%")
    for i, d in enumerate(ds):
        ax.text(i - 0.2, p1[i] + 1.2, f"{p1[i]:.0f}", ha="center", fontsize=8, color="#c0392b")
        ax.text(i + 0.2, p2[i] + 1.2, f"{p2[i]:.0f}", ha="center", fontsize=8, color="#2471a3")
    ax.axhline(base_all["p_fwd20_pos"] * 100, color="#c0392b", ls="--", lw=0.9, alpha=.7)
    ax.axhline(base_all["p_mfe10"] * 100, color="#2471a3", ls=":", lw=0.9, alpha=.7)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{lab}\nn={d['n']:,}\nR{d['r20_mean']:+.2f}"
                        for lab, d in zip(labels, ds)], fontsize=8.5)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 88)
    ax.grid(axis="y", alpha=.25)
    ax.tick_params(labelsize=9)
axes.flat[0].legend(fontsize=9, loc="upper left")
fig.text(0.01, 0.005,
         "口径：冻结v2候选9,830笔，触发日收盘判定、次日开盘买入；红=20日收盘收益>0概率，蓝=20日内最高摸到+10%概率（摸到≠卖到）；"
         "x标签R=20日退出(pivot止损+15%移动止盈+20日到期,扣0.30%摩擦)均值。虚线=形态本身基准。样本内分层、触发扎堆，环境档超额≈0主要是beta，详见platform_indicators.md。",
         fontsize=9.5, color="#444444")
plt.tight_layout(rect=[0, 0.025, 1, 0.94])
fig.savefig(os.path.join(BASE, "platform_indicators.png"), dpi=150)
plt.close(fig)

# ---- Markdown report with generated numbers ----
def fmt(d):
    return (f"| {d['bin']} | {d['n']:,} | {d['p_fwd20_pos']:.1%} | {d['p_mfe10']:.1%} | "
            f"{d['p_mfe20']:.1%} | {d['fwd20_mean']:+.2%} | {d['fwd20_med']:+.2%} | "
            f"{d['excess20_mean']:+.2%} | {d['r20_mean']:+.3f} | {d['r20_win']:.1%} | "
            f"{d['n_2017']:,} | {d['p_fwd20_pos_2017']:.1%} | {d['r20_mean_2017']:+.3f} |")
HEAD = ("| 分档 | n | P(20日>0) | P(摸+10%) | P(摸+20%) | 20日均 | 20日中位 | 超额均 | "
        "R20均 | R胜率 | 2017后n | 2017后P(>0) | 2017后R |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
def table(indicator):
    sub = out[out.indicator == indicator]
    return HEAD + "\n".join(fmt(d) for _, d in sub.iterrows()) + "\n"

cur = m.iloc[-1]
md = f"""# 平台站稳跟随：形态之外的指标建议与上涨概率
### 环境 / 相对强度 / 量 / 宽度等分层 · 口径一信号参考 · 2026-12-25

![指标分层图](platform_indicators.png)

> 口径：冻结 v2 候选 {base_all['n']:,} 笔（age5-9、宽度4-6%、box60≤30%、ret60≤20%、从未收破 pivot、次日开盘可执行），
> 触发日收盘判定、次日开盘买入，无未来函数。RS20=个股前20日涨幅−等权市场指数前20日涨幅（只用触发日及之前）。
> 「上涨概率」分三层报：P(20日收盘>0)=落袋为正，P(摸+10%/+20%)=20日内最高价摸到（摸到≠卖到），
> R20=pivot止损+15%移动止盈+20日到期、扣0.30%摩擦的均值。样本内分层，不是新冻结定义。

## 一句话结论

**形态本身：20日收盘为正 {base_all['p_fwd20_pos']:.1%}、摸+10% {base_all['p_mfe10']:.1%}、摸+20% {base_all['p_mfe20']:.1%}、
R20 {base_all['r20_mean']:+.2f}（胜率{base_all['r20_win']:.1%}）；2017后为正 {base_17['p_fwd20_pos']:.1%}、摸+10% {base_17['p_mfe10']:.1%}、R {base_17['r20_mean']:+.2f}。**
形态之外真正分层的第一是**环境尾风**（breadth 与市场前20日动量，要联合看，且旧 A级 breadth>0.6 太宽）；
第二是**站稳质量**（最小宽度不贴线、曾加速过 max_width>10%）；第三是个股绝对动量与未透支
（ret20 高、ret60 低、距MA60远、成交额偏小）。**相对强度 RS 高反而差**——那多半是市场弱、个股独强，
没有尾风；量比单看放量好、控制环境后过量反而差。宽度 4-6% 内部几乎不分层，它只是仓位标尺。

## 建议盘前名单这样标（影子展示，不改冻结定义）

1. **环境联合分级（替代只看 breadth>0.6）**：S尾风=breadth>0.9 或（breadth>0.8 且市场前20日>10%）；
   A=breadth>0.8 其余；B=breadth≤0.6 且市场前20日>5%（低 breadth 反弹）；C=其余。
   旧口径 breadth 0.6-0.8 实际是负期望档，混进 A级会误导仓位资格。
2. **个股清单分（0-5，排序用）**：ret20≥15%、量比0.95-2.0、min_width≥2%、amt20≤1.15亿、ret60≤10% 各1分。
   只在 S尾风里单调性清楚；C级里高分也只是把负期望拉回约零，救不了环境。
3. **降级标记**：量比>2 且环境非 S、min_width<1% 贴线、RS20>15pp（独强无尾风）、amt20>2.38亿大成交额。
4. 当前（2026-12-24）breadth60={cur.breadth60:.2f}、市场前20日 {cur.mkt_ret20_pre:+.1%}：
   属低 breadth 但指数反弹的背离组合，历史同格（breadth≤0.3 且市场前20日5-10%）样本极小，
   不能据此升级；仍按 C级观察、只挑极少数，名单照出、影子记账。

## 环境联合分级

{table("环境联合分级 env_tier")}
## 环境×个股清单分

"""
for t in ["S 尾风", "A breadth>0.8其余", "B 低breadth反弹", "C 其余"]:
    md += f"### {t}\n\n" + table(f"环境×清单分 {t}") + "\n"
md += "## 逐指标分层（图对应表）\n\n"
for title, *_ in PANELS:
    md += f"### {title.replace(chr(10),' ')}\n\n" + table(title.replace("\n", " ")) + "\n"
md += "## 其他指标\n\n"
for title, *_ in EXTRA:
    if title.startswith(("环境联合",)):
        continue
    md += f"### {title}\n\n" + table(title) + "\n"
md += """## 怎么读、丑话

- **环境档的钱是 beta 不是选股 alpha**：S尾风 20日均收益很高，但超额均约零（见表），
  且触发扎堆（breadth>0.9 档单日最多197只）。它决定的是「这段时间做不做、做多大」，
  不是「这只比那只强」。组合容量问题不变。
- **RS 反直觉要讲清**：形态已要求个股突破站稳，ret20 本来就不低；RS20 再高，
  主要是市场前20日弱。RS20≤0 档 P(20日>0) 最高，是市场普涨托着走，超额同样约零。
  盘前若标 RS，必须与 breadth/市场动量同屏，单标 RS 会把人带反。
- **量比**：单变量放量档好，是因为放量多发生在尾风期；环境内看，breadth≤0.8 时量比>2 最差，
  控制环境与动量后量比系数为负。建议量比只作 0.95-2.0 的「不塌不过热」清单项，不追爆量。
- **宽度**：4-4.5% 到 5.5-6% 的 P(>0) 几乎不动，摸+10% 略升只是离止损远。
  真正分层的是站稳过程：min_width≥2%（从未贴线）优于 <1%；max_width>10%（曾加速又回落到带内）
  最强但与动量尾部同源、超额约零，只记账排序，不进定义、防追高包装。
- **box60 越紧越差**（≤10% 档最弱）：紧箱体多是低波动小票，空间摸不到；25-30% 档摸+10% 最高
  但 R 胜率最低，是波动大。box 只保留 ≤30% 砍脏箱体，不再收紧。
- **成交额偏小占优**是小盘/流动性溢价，真实成交与冲击会吃掉一部分；清单分给 amt 只是排序，
  不是鼓励去买最冷门的。
- 全部为样本内分层（定义与阈值都看过数据），2017后方向大体一致但数值会打折；
  幸存者偏差、涨停开盘近似、触发扎堆同前。建议：盘前报告影子展示 S/A/B/C + 清单分，
  前瞻攒选中/放弃各30笔再判是否进 v3，不中途改冻结定义、不上机械仓位。

文件：`platform_indicators.py`（本脚本）、`platform_indicators_stats.csv`（全分层）、
`platform_indicators.png`（12面板图）；数据源 `platform_forming_5pct_candidate_trades.csv` +
`daily/2026-12-24/market.csv`。
"""
with open(os.path.join(BASE, "platform_indicators.md"), "w") as f:
    f.write(md)
print(out.head(2).to_string())
print("tiers")
print(out[out.indicator.str.startswith("环境")].to_string(index=False))
print("wrote platform_indicators.png/.md/_stats.csv", out.shape)
