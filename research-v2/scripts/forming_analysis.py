#!/usr/bin/env python3
"""形成中转化率与提前埋伏价值：统计 + 图。读 forming_episodes.csv。"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm; fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'); plt.rcParams['font.family']='Noto Sans CJK JP'
try:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
except Exception:
    pass
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
ep = pd.read_csv(os.path.join(BASE, "forming_episodes.csv"), parse_dates=["start_date"])
cov = pd.read_csv(os.path.join(BASE, "forming_coverage.csv"), parse_dates=["sig_date"])
ep["era"] = np.where(ep.start_date >= "2017-01-01", "2017后", "2017前")
NAMES = {"platform": "平台", "trough": "trough", "vcp": "VCP"}

def summ(g):
    n = len(g)
    conf = g[g.outcome == "confirmed"]
    early = g.dropna(subset=["early_r"])
    paired = conf.dropna(subset=["early_r", "conf_r"])
    return dict(
        n=n, conv=len(conf) / n if n else np.nan,
        final_rate=g.final_signal.mean() if n else np.nan,
        invalid_rate=g.invalidated.mean() if n else np.nan,
        wait_med=conf.wait.median() if len(conf) else np.nan,
        wait_mean=conf.wait.mean() if len(conf) else np.nan,
        early_n=len(early), early_r=early.early_r.mean() if len(early) else np.nan,
        early_r_med=early.early_r.median() if len(early) else np.nan,
        early_win=(early.early_r > 0).mean() if len(early) else np.nan,
        early_touch10=early.early_touch10_first.mean() if len(early) else np.nan,
        early_width=early.early_width.median() if len(early) else np.nan,
        conf_r=paired.conf_r.mean() if len(paired) else np.nan,
        paired_early_r=paired.early_r.mean() if len(paired) else np.nan,
        paired_n=len(paired),
        conf_touch10=paired.conf_touch10_first.mean() if len(paired) else np.nan,
        paired_early_touch10=paired.early_touch10_first.mean() if len(paired) else np.nan,
    )

rows = []
for form in ["platform", "trough", "vcp"]:
    for era in ["全期", "2017前", "2017后"]:
        g = ep[ep.form == form] if era == "全期" else ep[(ep.form == form) & (ep.era == era)]
        rows.append(dict(form=form, era=era, **summ(g)))
stats = pd.DataFrame(rows)
stats.to_csv(os.path.join(BASE, "forming_stats.csv"), index=False)
print(stats.to_string(float_format=lambda x: f"{x:.3f}"))

# 平台按缺条件数分层
pf = ep[ep.form == "platform"]
print("\n平台 n_miss 分层（全期 / 2017后）:")
for era in ["全期", "2017后"]:
    g = pf if era == "全期" else pf[pf.era == era]
    t = g.groupby("n_miss").apply(lambda x: pd.Series(dict(
        n=len(x), conv=(x.outcome == "confirmed").mean(),
        early_r=x.early_r.mean())))
    print(era); print(t.to_string(float_format=lambda x: f"{x:.4f}"))

# 覆盖率
print("\n确认信号被形成中覆盖率:")
for form in ["trough", "vcp"]:
    for era, lo, hi in [("全期", "2009-01-01", "2100-01-01"),
                        ("2017后", "2017-01-01", "2100-01-01")]:
        g = cov[(cov.form == form) & (cov.sig_date >= lo) & (cov.sig_date < hi)]
        print(form, era, len(g), f"{g.covered.mean():.1%}" if len(g) else "-")

# 结局构成
print("\n结局构成:")
print(ep.groupby(["form", "outcome"]).size().unstack(fill_value=0))

# ---- 图 ----
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
forms = ["platform", "trough", "vcp"]
labels = [NAMES[f] for f in forms]
full = stats[stats.era == "全期"].set_index("form").loc[forms]
post = stats[stats.era == "2017后"].set_index("form").loc[forms]
x = np.arange(3); w = 0.36
axes[0].bar(x - w/2, full.conv * 100, w, label="全期")
axes[0].bar(x + w/2, post.conv * 100, w, label="2017后")
axes[0].set_xticks(x, labels); axes[0].set_ylabel("转化率 %")
axes[0].set_title("形成中→确认转化率"); axes[0].legend()
for i, v in enumerate(full.conv * 100):
    axes[0].text(i - w/2, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
axes[1].bar(x - w/2, full.early_r, w, label="提前埋伏(全部形成中)")
axes[1].bar(x + w/2, full.conf_r, w, label="确认后买(已转化子集)")
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_xticks(x, labels); axes[1].set_ylabel("平均 R（含0.30%摩擦）")
axes[1].set_title("提前埋伏 vs 确认后买"); axes[1].legend(fontsize=8)
for i, v in enumerate(full.early_r):
    axes[1].text(i - w/2, v, f"{v:.2f}", ha="center",
                 va="bottom" if v >= 0 else "top", fontsize=9)
for i, v in enumerate(full.conf_r):
    axes[1].text(i + w/2, v, f"{v:.2f}", ha="center",
                 va="bottom" if v >= 0 else "top", fontsize=9)
axes[2].bar(x - w/2, full.invalid_rate * 100, w, label="失效概率")
axes[2].bar(x + w/2, full.wait_med, w, label="转化等待中位(日)")
axes[2].set_xticks(x, labels); axes[2].set_title("失效概率% 与等待天数")
axes[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(BASE, "forming_compare.png"), dpi=150)
print("saved forming_compare.png, forming_stats.csv")
