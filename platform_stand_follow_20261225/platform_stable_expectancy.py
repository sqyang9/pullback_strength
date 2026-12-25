#!/usr/bin/env python3
"""平台站稳: 不求最强拟合, 求稳定期望.
大数概率 + 仓位/止损定期望 + 四种退出 + 分年/时序切分/去扎堆/组合容量.
数据: platform_forward20_paths.npz (9795笔完整20日路径) + platform_ta_trades.csv (环境分级).
四种退出事先定义同 platform_exit4: 价格-8%最后防线/结构收破pivot/时间第5·10日未展开/
逻辑前5日连续2日收<-2%且未摸+3%; T+1后退出, 摩擦0.30%, 1R=买点到pivot距离.
注意: 环境阈值本身是样本内发现的, 时序切分只是伪样本外; 真样本外靠前瞻影子账.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = os.path.dirname(os.path.abspath(__file__))
FEE = 0.003
rng = np.random.default_rng(20261225)

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

z = np.load(os.path.join(BASE, "platform_forward20_paths.npz"))
P, H, L = z["P"], z["H"], z["L"]
meta = pd.read_csv(os.path.join(BASE, "platform_forward20_meta.csv"), parse_dates=["entry_date"])
q = pd.read_csv(os.path.join(BASE, "platform_ta_trades.csv"), parse_dates=["entry_date", "date"])
j = meta.merge(q.drop(columns=["breadth60", "year"]), on=["sym", "entry_date"], how="left")
assert len(j) == 9795 and j.entry_width.notna().all() and j.env.notna().all()

pivot_ret = -j.entry_width.values
Runit = j.entry_width.values


def sim(price=0.08, structure=True, time_=True, logic=True):
    n = len(P)
    ret = P[:, -1].copy(); day = np.full(n, 19)
    kind = np.array(["到期20日"] * n, dtype=object); alive = np.ones(n, bool)
    mfe = np.maximum.accumulate(H, axis=1)
    for d in range(1, 20):
        hit = alive & (L[:, d] <= -price) if price else np.zeros(n, bool)
        ret[hit] = -price; day[hit] = d; kind[hit] = "价格止损"; alive &= ~hit
        if d == 19:
            break
        ex = []
        if structure:
            ex.append(("结构止损", alive & (P[:, d] <= pivot_ret)))
        if logic and d <= 5:
            ex.append(("逻辑止损", alive & (P[:, d] < -0.02) & (P[:, d - 1] < -0.02) & (mfe[:, d] < 0.03)))
        if time_:
            t = np.zeros(n, bool)
            if d == 4:
                t = (P[:, d] <= 0) & (mfe[:, d] < 0.03)
            if d == 9:
                t = (P[:, d] < 0.02) & (mfe[:, d] < 0.05)
            ex.append(("时间止损", alive & t))
        for name, m in ex:
            m = m & alive
            ret[m] = P[m, d]; day[m] = d; kind[m] = name; alive &= ~m
    return ret - FEE, day + 1, kind


net, hold, kind = sim()
j["net"] = net; j["hold"] = hold; j["kind"] = kind; j["R"] = net / Runit
j["wave"] = ((j.year == 2015)
             | ((j.entry_date >= "2019-02-01") & (j.entry_date <= "2019-04-30"))
             | ((j.entry_date >= "2024-09-01") & (j.entry_date <= "2024-11-30")))

GATES = {
    "全池v2": np.ones(len(j), bool),
    "breadth>0.6": (j.breadth60 > 0.6).values,
    "breadth>0.8(S+A)": (j.breadth60 > 0.8).values,
    "非C(S+A+B)": (j.env != "C").values,
    "C级": (j.env == "C").values,
}


def cap_mean(d, k, seeds=50):
    groups = [g.R.values for _, g in d.groupby("entry_date")]
    vals = []
    for _ in range(seeds):
        picked = np.concatenate([rng.choice(g, size=min(k, len(g)), replace=False) for g in groups])
        vals.append(picked.mean())
    return float(np.mean(vals)), float(np.std(vals))


def gate_stats(mask, label):
    d = j[mask]
    w, l = d[d.R > 0], d[d.R <= 0]
    sizes = d.groupby("entry_date").size()
    date_mean = d.groupby("entry_date").R.mean()
    cap3, cap3_sd = cap_mean(d, 3)
    ex = d[~d.wave]
    return dict(
        gate=label, n=len(d), days=int(d.entry_date.nunique()), max_per_day=int(sizes.max()),
        top10day_share=sizes.nlargest(10).sum() / len(d),
        exp_R=d.R.mean(), med_R=d.R.median(), sd_R=d.R.std(),
        win=(d.net > 0).mean(), avg_win_R=w.R.mean(), avg_loss_R=l.R.mean(),
        breakeven_win=-l.R.mean() / (w.R.mean() - l.R.mean()),
        p_R2=(d.R >= 2).mean(), p_R_le_m1=(d.R <= -1).mean(),
        avg_ret=d.net.mean(), hold=d.hold.mean(),
        date_eq_R=date_mean.mean(), date_eq_pos=(date_mean > 0).mean(),
        cap3_R=cap3, cap3_sd=cap3_sd,
        ex_wave_n=len(ex), ex_wave_R=ex.R.mean(),
        ex_wave_date_eq=ex.groupby("entry_date").R.mean().mean(),
        trim_top1_R=d[d.R < d.R.quantile(0.99)].R.mean(),
    )


stats = pd.DataFrame([gate_stats(m, k) for k, m in GATES.items()])
stats.to_csv(os.path.join(BASE, "platform_stable_expectancy_stats.csv"), index=False)

# ---- 时序切分 (伪样本外) + 分年 ----
periods = {"<=2016": j.year <= 2016, ">=2017": j.year >= 2017,
           "<=2020": j.year <= 2020, ">=2021": j.year >= 2021, "2024+": j.year >= 2024}
split_rows = []
for gl, gm in GATES.items():
    for pl, pm in periods.items():
        d = j[gm & pm.values]
        if len(d):
            split_rows.append(dict(gate=gl, period=pl, n=len(d), days=d.entry_date.nunique(),
                                   exp_R=d.R.mean(), win=(d.net > 0).mean(),
                                   date_eq_R=d.groupby("entry_date").R.mean().mean()))
splits = pd.DataFrame(split_rows)

year_rows = []
for y, d in j.groupby("year"):
    row = dict(year=int(y))
    for gl, gm in [("all", np.ones(len(j), bool)), ("b08", (j.breadth60 > 0.8).values),
                   ("nonC", (j.env != "C").values)]:
        dd = d[gm[d.index]]
        row[f"n_{gl}"] = len(dd)
        row[f"R_{gl}"] = dd.R.mean() if len(dd) else np.nan
    year_rows.append(row)
yearly = pd.DataFrame(year_rows)
yearly.to_csv(os.path.join(BASE, "platform_stable_expectancy_yearly.csv"), index=False)
splits.to_csv(os.path.join(BASE, "platform_stable_expectancy_splits.csv"), index=False)

# ---- 按日期聚类 bootstrap: 均值CI + 100笔块 ----
boot = {}
for gl in ["全池v2", "breadth>0.8(S+A)", "非C(S+A+B)", "C级"]:
    d = j[GATES[gl]]
    groups = [g.R.values for _, g in d.groupby("entry_date")]
    gs = np.array([g.sum() for g in groups]); gc = np.array([len(g) for g in groups], float)
    idx = rng.integers(0, len(groups), (2000, len(groups)))
    means = gs[idx].sum(1) / gc[idx].sum(1)
    block = np.empty(2000)
    for i in range(2000):
        vals = []
        while len(vals) < 100:
            vals.extend(groups[rng.integers(len(groups))])
        block[i] = np.mean(vals[:100])
    boot[gl] = dict(ci_lo=np.quantile(means, 0.025), ci_hi=np.quantile(means, 0.975),
                    block100_pos=(block > 0).mean(), block100_p5=np.quantile(block, 0.05),
                    block=block)

# ---- 组合容量模拟: 风险定仓 ----
# 预计算组合模拟数组
j["exit_date"] = pd.to_datetime(np.busday_offset(j.entry_date.values.astype("datetime64[D]"),
                                                  (j.hold.values - 1).astype(int), roll="forward"))
_env = j.env.values; _ew = j.entry_width.values; _net = j.net.values; _R = j.R.values
_amt = j.amt20.values; _ed = j.entry_date.values; _xd = j.exit_date.values


def portfolio(mask, risk_map, maxpos=8, maxday=3, poscap=0.15, grosscap=0.80,
              sort="amt", seed=1):
    idx = np.where(mask)[0]
    if sort == "amt":
        idx = idx[np.lexsort((-_amt[idx], _ed[idx].astype("datetime64[D]").astype(int)))]
    else:
        r = np.random.default_rng(seed)
        idx = idx[np.lexsort((r.random(len(idx)), _ed[idx].astype("datetime64[D]").astype(int)))]
    eq = 1.0; open_pos = []; taken = []
    curve = [(pd.Timestamp(_ed[idx].min()), 1.0)]
    cur_date = None; cnt = 0
    for i in idx:
        date = _ed[i]
        if date != cur_date:
            cur_date = date; cnt = 0
            still = []
            for p in open_pos:
                if p[0] < date:
                    eq += p[2]; curve.append((pd.Timestamp(p[0]), eq))
                else:
                    still.append(p)
            open_pos = still
        if cnt >= maxday or len(open_pos) >= maxpos:
            continue
        rk = risk_map.get(_env[i], 0.0)
        if rk <= 0:
            continue
        pos = min(poscap, rk / _ew[i])
        if sum(p[1] for p in open_pos) + pos > grosscap:
            continue
        p = (_xd[i], pos, eq * pos * _net[i], _R[i], _net[i])
        open_pos.append(p); taken.append(p); cnt += 1
    for p in sorted(open_pos, key=lambda x: x[0]):
        eq += p[2]; curve.append((pd.Timestamp(p[0]), eq))
    c = pd.DataFrame(curve, columns=["date", "equity"]).sort_values("date")
    t = pd.DataFrame(taken, columns=["exit_date", "pos", "pnl", "R", "net"])
    yrs = (j.entry_date.max() - j.entry_date.min()).days / 365.25
    dd = (c.equity / c.equity.cummax() - 1).min()
    return dict(taken=len(t), final=eq, cagr=eq ** (1 / yrs) - 1, maxdd=dd,
                avg_pos=t.pos.mean(), exp_R_taken=t.R.mean(), win=(t.net > 0).mean(),
                curve=c, trades=t)


port_defs = [
    ("全池 风险0.5%/笔", GATES["全池v2"], {e: 0.005 for e in "SABC"}),
    ("分级 S0.25/A·B0.125/C0", GATES["全池v2"], {"S": 0.0025, "A": 0.00125, "B": 0.00125, "C": 0.0}),
    ("分级 S0.5/A·B0.25/C0", GATES["全池v2"], {"S": 0.005, "A": 0.0025, "B": 0.0025, "C": 0.0}),
    ("breadth>0.8 风险0.5%", GATES["breadth>0.8(S+A)"], {e: 0.005 for e in "SABC"}),
    ("C级 风险0.5%(对照)", GATES["C级"], {e: 0.005 for e in "SABC"}),
]
ports = {}
port_rows = []
for label, mask, rm in port_defs:
    p = portfolio(mask, rm)
    ports[label] = p
    port_rows.append(dict(rule=label, **{k: p[k] for k in
                       ["taken", "final", "cagr", "maxdd", "avg_pos", "exp_R_taken", "win"]}))
# 随机挑选敏感性 (分级0.25版, 20种子)
rand_final = [portfolio(GATES["全池v2"], {"S": 0.0025, "A": 0.00125, "B": 0.00125, "C": 0.0},
                        sort="rand", seed=s)["final"] for s in range(20)]
port_df = pd.DataFrame(port_rows)
port_df.to_csv(os.path.join(BASE, "platform_stable_expectancy_portfolio.csv"), index=False)

# ---- 四种退出构成 (非C) ----
exits = (j[GATES["非C(S+A+B)"]].groupby("kind")
         .agg(n=("R", "size"), exp_R=("R", "mean"), avg_ret=("net", "mean"), hold=("hold", "mean")))
exits["share"] = exits.n / exits.n.sum()

pd.set_option("display.width", 250)
print(stats.round(3).to_string(index=False))
print("\n", splits.round(3).to_string(index=False))
print("\n", yearly.round(2).to_string(index=False))
print("\n", port_df.round(3).to_string(index=False))
print("random-select final median/range:", np.median(rand_final), min(rand_final), max(rand_final))
print("\nboot:", {k: {kk: round(float(vv), 3) for kk, vv in v.items() if kk != "block"}
                  for k, v in boot.items()})
print("\nexits nonC:\n", exits.round(3).to_string())

# ---- 图 ----
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("平台站稳 · 稳定期望(不用最强拟合): 大数概率 × 仓位止损 × 四种退出",
             fontsize=16, fontweight="bold")
ax = axes[0, 0]
x = np.arange(len(yearly)); wdt = 0.38
ax.bar(x - wdt / 2, yearly.R_all, wdt, label="全池", color="#8aa8c8")
ax.bar(x + wdt / 2, yearly.R_b08, wdt, label="breadth>0.8", color="#c0392b")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(yearly.year, rotation=45, fontsize=8)
ax.set_ylabel("期望 R/笔(四种退出)"); ax.legend(fontsize=9)
ax.set_title("① 分年期望: 多数年份≤0, 靠2015/2019/2024三波", fontsize=12)

ax = axes[0, 1]
labels = ["全池v2", "breadth>0.6", "breadth>0.8(S+A)", "非C(S+A+B)", "C级"]
sub = stats.set_index("gate").loc[labels]
xx = np.arange(len(labels)); wdt = 0.2
for i, (col, lab, colr) in enumerate([("exp_R", "原始(每笔等权)", "#8aa8c8"),
                                     ("date_eq_R", "按日等权", "#2e7d6b"),
                                     ("cap3_R", "每日最多3笔", "#e67e22"),
                                     ("ex_wave_R", "剔三波普涨", "#c0392b")]):
    ax.bar(xx + (i - 1.5) * wdt, sub[col], wdt, label=lab, color=colr)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("期望 R/笔"); ax.legend(fontsize=8)
ax.set_title("② 去扎堆后还剩多少: 原始期望被同日扎堆放大", fontsize=12)

ax = axes[1, 0]
for label, colr in [("全池 风险0.5%/笔", "#8aa8c8"),
                    ("分级 S0.25/A·B0.125/C0", "#2e7d6b"),
                    ("分级 S0.5/A·B0.25/C0", "#c0392b")]:
    c = ports[label]["curve"]
    ax.plot(c.date, c.equity, label=label, color=colr, lw=1.6)
ax.set_yscale("log"); ax.axhline(1, color="k", lw=0.8)
ax.set_ylabel("净值(对数, 已实现口径)"); ax.legend(fontsize=9)
ax.set_title("③ 组合容量模拟: 最多8仓/日3笔/单仓≤15%/总仓≤80%", fontsize=12)

ax = axes[1, 1]
ax.hist(boot["非C(S+A+B)"]["block"], bins=40, alpha=0.65, color="#2e7d6b",
        label=f"非C: 100笔为正概率{boot['非C(S+A+B)']['block100_pos']:.0%}")
ax.hist(boot["C级"]["block"], bins=40, alpha=0.65, color="#c0392b",
        label=f"C级: 100笔为正概率{boot['C级']['block100_pos']:.0%}")
ax.axvline(0, color="k", lw=1)
ax.set_xlabel("100笔平均 R/笔(按入场日整簇抽样)"); ax.set_ylabel("频数"); ax.legend(fontsize=9)
ax.set_title("④ 大数定律打折: 同日信号相关, 100笔≠100个独立样本", fontsize=12)

fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(BASE, "platform_stable_expectancy.png"), dpi=150)

# ---- 报告 ----
def g(label):
    return stats.set_index("gate").loc[label]

all_, b08, nonc, c_ = g("全池v2"), g("breadth>0.8(S+A)"), g("非C(S+A+B)"), g("C级")
tier = ports["分级 S0.25/A·B0.125/C0"]
tier5 = ports["分级 S0.5/A·B0.25/C0"]
neg_years_all = int((yearly.R_all <= 0).sum()); neg_years_b08 = int((yearly.R_b08 <= 0).sum())
b08_years = int(yearly.R_b08.notna().sum())

md = f"""# 平台站稳: 不用最强拟合, 要稳定期望
### 大数概率 · 仓位止损定期望 · 四种退出 · 2026-12-25

![稳定期望图](platform_stable_expectancy.png)

> 口径: 冻结v2候选完整20日路径 {len(j):,} 笔, 次日开盘买, T+1后退出, 摩擦0.30%。
> 1R=买点到pivot的结构距离(中位{np.median(Runit):.2%})。四种退出事先写死:
> **价格**盘中-8%(最后防线)/**结构**收盘≤pivot/**时间**第5日收≤0且最大涨幅<3%或第10日收<+2%且<5%/
> **逻辑**前5日连续2日收<-2%且从未摸+3%; 无止盈封顶, 20日到期。
> 收盘类退出按当日收盘近似、价格止损按止损价成交, 均偏乐观(跳空/次日滑点未计)。
> 环境阈值是样本内发现的, 下文时序切分只是**伪样本外**; 真样本外只能靠前瞻影子账。

## 一句话结论

**稳定期望存在, 但不在形态本身, 在「环境门+小风险+限扎堆」里, 而且量级要打对折看。**
全池原始期望 {all_.exp_R:+.2f}R/笔是被同日扎堆放大的: 按入场日等权只剩 {all_.date_eq_R:+.3f}R,
剔掉2015/2019春/2024秋三波普涨后 {all_.ex_wave_R:+.3f}R≈零。真正能事先执行的大数版本是:
**C级不做, A/B半份风险预算, S一份风险预算, 每日最多3笔、最多8仓**——非C池 {int(nonc.n):,} 笔、
{int(nonc.days)} 个入场日, 原始 {nonc.exp_R:+.2f}R、按日等权 {nonc.date_eq_R:+.3f}R、每日限3笔 {nonc.cap3_R:+.3f}R、
剔三波仍 {nonc.ex_wave_R:+.3f}R(按日等权 {nonc.ex_wave_date_eq:+.3f}R)。这才是可以拿去定仓位的期望:
**约 +0.1~0.4R/笔, 不是 +1R, 更不是极致组合的 +2.57R。**

## 大数概率: 胜率低, 靠赔率, 且样本不独立

| 池 | n | 入场日 | 胜率 | 平均赢 | 平均亏 | 盈亏比 | 保本胜率 | 期望R | 中位R | R≥2 | R≤-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for lab in ["全池v2", "breadth>0.6", "breadth>0.8(S+A)", "非C(S+A+B)", "C级"]:
    r = g(lab)
    md += (f"| {lab} | {int(r.n):,} | {int(r.days)} | {r.win:.1%} | {r.avg_win_R:+.2f}R | "
           f"{r.avg_loss_R:+.2f}R | {r.avg_win_R/-r.avg_loss_R:.2f} | {r.breakeven_win:.1%} | "
           f"**{r.exp_R:+.3f}** | {r.med_R:+.2f} | {r.p_R2:.1%} | {r.p_R_le_m1:.1%} |\n")

md += f"""
白话: 这是**低胜率、高赔率**的生意。非C胜率 {nonc.win:.1%}, 赢时平均 {nonc.avg_win_R:+.2f}R、亏时 {nonc.avg_loss_R:+.2f}R,
保本只需要 {nonc.breakeven_win:.1%} 胜率, 实际高出约 {(nonc.win-nonc.breakeven_win)*100:.0f} 个百分点——期望就是从这条缝里来的。
C级胜率 {c_.win:.1%} 低于保本线 {c_.breakeven_win:.1%}, 期望 {c_.exp_R:+.3f}R, 这就是C级不做的全部理由, 不用看任何指标。

但大数定律要打折: {int(nonc.n):,} 笔只来自 {int(nonc.days)} 个入场日, 单日最多 {int(nonc.max_per_day)} 笔、
前10个入场日占 {nonc.top10day_share:.0%}。同日信号同涨同跌, 不是独立样本。按入场日整簇bootstrap:
非C期望95%区间 [{boot['非C(S+A+B)']['ci_lo']:+.2f}, {boot['非C(S+A+B)']['ci_hi']:+.2f}]R;
随机攒100笔(整簇抽)为正概率 {boot['非C(S+A+B)']['block100_pos']:.0%}, 5分位 {boot['非C(S+A+B)']['block100_p5']:+.2f}R/笔。
C级100笔为正概率只有 {boot['C级']['block100_pos']:.0%}。**100笔不够定生死, 要按「波次」数样本, 不是按笔数。**

## 去扎堆与剔波次: 期望的真实量级

| 池 | 原始R | 按日等权 | 每日≤3笔 | 剔三波普涨 | 剔三波按日等权 | 去最大1%赢家 |
|---|---:|---:|---:|---:|---:|---:|
"""
for lab in ["全池v2", "breadth>0.6", "breadth>0.8(S+A)", "非C(S+A+B)", "C级"]:
    r = g(lab)
    md += (f"| {lab} | {r.exp_R:+.3f} | {r.date_eq_R:+.3f} | {r.cap3_R:+.3f} | "
           f"{r.ex_wave_R:+.3f} | {r.ex_wave_date_eq:+.3f} | {r.trim_top1_R:+.3f} |\n")

md += f"""
读法: 每一列都是把「同一波行情重复计数」剥掉一层。剥到底, 全池归零、breadth>0.8剩 {b08.ex_wave_date_eq:+.3f}R、
非C剩 {nonc.ex_wave_date_eq:+.3f}R。**稳定期望的下限锚就定在这里: +0.1R/笔上下**;
上限锚是每日限3笔的 {nonc.cap3_R:+.3f}R。定仓位用下限, 做预算用上限, 别反过来。

## 分年与时序切分(伪样本外)

全池 {len(yearly)} 年里 {neg_years_all} 年期望≤0; breadth>0.8 有信号的 {b08_years} 年里 {neg_years_b08} 年≤0。
期望集中在2015、2019、2024三年, 其余年份大多在零附近或为负——**它不是每年稳定产出的策略,
是等尾风年/尾风波次的策略, 空仓等待本身就是规则的一部分。** 当前breadth60=0.25属C级, 按规则就是不做。

| 池 | ≤2016 n/R | ≥2017 n/R | ≤2020 n/R | ≥2021 n/R | 2024+ n/R |
|---|---|---|---|---|---|
"""
for lab in ["全池v2", "breadth>0.8(S+A)", "非C(S+A+B)", "C级"]:
    cells = []
    for pl in ["<=2016", ">=2017", "<=2020", ">=2021", "2024+"]:
        r = splits[(splits.gate == lab) & (splits.period == pl)]
        cells.append(f"{int(r.n.iloc[0]):,}/{r.exp_R.iloc[0]:+.2f}" if len(r) else "—")
    md += f"| {lab} | " + " | ".join(cells) + " |\n"

md += f"""
时序上非C前后段都为正, 但后段同样靠2024一波; 这只能说明规则不是单一年份的巧合,
不能证明未来——阈值毕竟是看过全样本定的。真验证: 影子账前瞻攒满**一个完整非C波次+30笔选中**再议仓位。

## 仓位与止损怎么定期望

**仓位公式(事先写死)**: 单笔计划风险 = 账户 × 风险预算(S {0.25:.2f}% / A·B {0.125:.3f}% / C 0);
仓位 = 计划风险 ÷ 结构距离(entry_width), 单仓上限15%, 最多8仓, 每日新开≤3笔, 总仓≤80%。
例: 结构距离5%时, S仓位=0.25%÷5%=5%账户, A/B=2.5%。结构距离越宽仓位越小——**止损距离决定仓位, 不是反过来。**

**期望换算**: 每笔账户期望 ≈ 风险预算 × E[R]。用下限锚+0.1R: S每笔约 +0.025%账户;
用限3笔锚{nonc.cap3_R:+.2f}R: 约 +{0.25*nonc.cap3_R:.3f}%账户。实际亏损会超过1R(价格止损-8%≈-1.7R, 最差{nonc.exp_R and j[GATES['非C(S+A+B)']].R.min():+.1f}R),
所以风险预算是「计划值」不是「最大值」, 这正是预算只给0.25%的原因。

组合容量模拟(成交额大优先挑选, 已知会拖累; 随机挑选20种子终值中位{np.median(rand_final):.2f}):

| 规则 | 实际成交/信号 | 终值 | 年化 | 最大回撤(已实现) | 实际成交期望R | 胜率 |
|---|---:|---:|---:|---:|---:|---:|
"""
for _, r in port_df.iterrows():
    md += (f"| {r.rule} | {int(r.taken):,} | {r.final:.2f} | {r.cagr:+.1%} | {r.maxdd:.1%} | "
           f"{r.exp_R_taken:+.3f} | {r.win:.0%} |\n")

md += f"""
丑话: 年化不高是因为尾风波次稀少、大量时间空仓, 且回撤是已实现口径(不含持仓浮亏, 真回撤更深);
全池无门控直接做是负的, C级单独做亏到0.33——**环境门不是优化项, 是生死项。**
风险预算翻倍(0.5%)年化只从{tier['cagr']:+.1%}升到{tier5['cagr']:+.1%}, 回撤从{tier['maxdd']:.0%}深到{tier5['maxdd']:.0%},
不划算, 维持0.25%档影子验证。

## 四种退出在非C池的构成

| 退出 | 占比 | 期望R | 平均收益 | 平均持有 |
|---|---:|---:|---:|---:|
"""
for k in ["价格止损", "结构止损", "逻辑止损", "时间止损", "到期20日"]:
    if k in exits.index:
        r = exits.loc[k]
        md += f"| {k} | {r.share:.1%} | {r.exp_R:+.2f} | {r.avg_ret:+.1%} | {r.hold:.1f}日 |\n"

md += """
价格止损只触发小部分、是最后防线; 结构/逻辑/时间负责提前撤退; 钱在到期那批右尾里。
四种退出的作用是把单笔亏损分布收窄到仓位公式能承受的范围, 不是提高期望——
没有它们, 1R的定义就不存在, 仓位也就无从定起。「不及预期」已全部事先量化, 不留临场判断。

## 冻结的稳定版规则(影子, 不改v2定义)

1. 形态v2触发, 次日开盘可执行才记; 不叠清单分/RS/MACD等拟合项(只记账观察)。
2. 环境定风险: C=0(只记账), A/B=0.125%账户, S=0.25%账户; 仓位=风险÷结构距离, 单仓≤15%。
3. 容量: 每日新开≤3笔(成交额大优先, 流动性优先于拟合排序), 最多8仓, 总仓≤80%。
4. 四种退出按上表事先执行, 无止盈封顶, 20日到期。
5. 验收标准事先写死: 前瞻一个完整非C波次且选中≥30笔, 按日等权期望>0且实际成交期望>0,
   才谈放大风险预算; 否则维持影子或降级。样本内不再调阈值。

文件: `platform_stable_expectancy.py` / `_stats.csv` / `_yearly.csv` / `_splits.csv` / `_portfolio.csv` / `.png`。
"""
with open(os.path.join(BASE, "platform_stable_expectancy.md"), "w") as f:
    f.write(md)
print("\nwrote md/png/csv")
