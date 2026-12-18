"""统计图套件：热力图 / 分布 / 分年度 / 漏斗 / Bootstrap。"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"E:\00_programing\A股数据\research\pullback_strength"
FIG = os.path.join(ROOT, "03_figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ORDER = ["A", "I", "H", "F", "B", "E", "G", "C", "D", "X"]
NAMES = {
    "A": "A 浅踩MA10", "B": "B 深踩MA20收回", "C": "C 缩量横盘",
    "D": "D 快速V反", "E": "E 破位MA20", "F": "F 反复缠绕",
    "G": "G 回落MA20上沿", "H": "H 放量回踩", "I": "I 常态量回踩",
    "X": "X 其他",
}
HZ = [5, 10, 20, 40]
CMAP = LinearSegmentedColormap.from_list(
    "cn", ["#2e9e6b", "#9fe1cb", "#ffffff", "#f5c4b3", "#d64545"])


def heat(ax, mat, title, fmt="{:+.1f}", vmin=None, vmax=None, star=None):
    im = ax.imshow(mat, cmap=CMAP, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(HZ)))
    ax.set_xticklabels([f"{h}日" for h in HZ], fontsize=10)
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels([NAMES.get(k, k) for k in mat.index], fontsize=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iloc[i, j]
            if np.isfinite(v):
                s = f" {fmt.format(v)}"
                if star is not None and star.iloc[i, j]:
                    s += " *"
                frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.5
                ax.text(j, i, s, ha="center", va="center", fontsize=9.5,
                        color="white" if (frac > 0.72 or frac < 0.28) else "#26215C")
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.axhline(mat.index.get_loc("X") - 0.5, color="#5F5E5A", lw=1.2, ls="--") \
        if "X" in mat.index else None
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def main():
    ev = pd.read_parquet(os.path.join(ROOT, "02_build", "event_returns.parquet"))
    labs = [k for k in ORDER if k in ev.label.unique()]
    ev["label"] = pd.Categorical(ev.label, categories=labs, ordered=True)

    # ---- 图1/2：形态 × 持有期 ----
    mean_m = ev.groupby("label", observed=True)[[f"ex_sec_net{h}" for h in HZ]].mean() * 100
    med_m = ev.groupby("label", observed=True)[[f"ex_sec_net{h}" for h in HZ]].median() * 100
    win_m = ev.groupby("label", observed=True)[[f"ex_sec_net{h}" for h in HZ]].apply(
        lambda g: (g > 0).mean()) * 100
    n_s = ev.groupby("label", observed=True).size()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    v = np.nanmax(np.abs(mean_m.values))
    heat(axes[0], mean_m, "平均超额收益 %（相对板块指数，扣0.2%成本）",
         vmin=-v, vmax=v)
    heat(axes[1], win_m, "胜率 %（超额>0 占比）", fmt="{:.0f}", vmin=30, vmax=55)
    for ax in axes:
        ax.set_yticklabels([f"{NAMES[k]}   n={n_s[k]:,}" for k in mean_m.index],
                           fontsize=10)
    fig.suptitle("强势板块×强势个股：回踩形态 → 未来超额收益", fontsize=14,
                 fontweight="bold", x=0.02, ha="left")
    fig.text(0.02, 0.015, "样本 2010-2026，剔除 T+1 一字涨停与停牌；* 为块自助法 95% CI 不含 0（见图4）",
             fontsize=9, color="#5F5E5A")
    fig.subplots_adjust(left=0.16, right=0.99, top=0.86, bottom=0.12, wspace=0.45)
    fig.savefig(os.path.join(FIG, "01_heat_overall.png"), dpi=140, facecolor="white")
    plt.close(fig)

    # ---- 图3：收益分布箱线 ----
    fig, ax = plt.subplots(figsize=(11, 5.6))
    data, pos, cols, kept = [], [], [], []
    for i, lab in enumerate(labs):
        s = ev[ev.label == lab].ex_sec_net20.dropna() * 100
        if len(s) >= 50:
            data.append(s.values)
            pos.append(i)
            kept.append(lab)
            cols.append("#d64545" if s.median() > 0 else "#2e9e6b")
    bp = ax.boxplot(data, positions=pos, vert=True, widths=0.55, showfliers=False,
                    patch_artist=True, medianprops=dict(color="white", lw=1.6),
                    boxprops=dict(lw=0.8), whiskerprops=dict(color="#888780"),
                    capprops=dict(color="#888780"))
    for patch, cc in zip(bp["boxes"], cols):
        patch.set_facecolor(cc)
        patch.set_alpha(0.55)
        patch.set_edgecolor("#444441")
    rng = np.linspace(0, 1, 200)
    for i, d in enumerate(data):
        q = np.quantile(d, rng)
        ax.plot(np.full_like(q, i) + (rng - 0.5) * 0.32, q, color="#5F5E5A",
                lw=0.5, alpha=0.35)
    ax.axhline(0, color="#A32D2D", lw=1.0, ls="--", alpha=0.8)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{NAMES[l]}\nn={len(d):,}" for l, d in zip(kept, data)],
                       fontsize=9.5)
    ax.set_ylabel("20日超额收益 %（相对板块，扣成本）")
    ax.set_title("各形态未来 20 日超额收益分布（箱体=四分位，灰线=分位轮廓，离群点隐藏）",
                 fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.grid(True, axis="y", color="#e8e8e8", lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "02_dist_box.png"), dpi=140, facecolor="white")
    plt.close(fig)

    # ---- 图4：块自助法置信区间 ----
    print("块自助法（按自然周分块，2000 次）...", flush=True)
    ev["week"] = ev.date.dt.strftime("%G-%V")
    rng_ = np.random.default_rng(7)
    ci_rows = []
    for lab in labs:
        g = ev[ev.label == lab].dropna(subset=["ex_sec_net20"])
        if len(g) < 100:
            continue
        weeks = g.groupby("week").ex_sec_net20.apply(list)
        vals = np.concatenate(weeks.values)
        wl = [np.array(w) for w in weeks.values]
        boots = np.empty(2000)
        for b in range(2000):
            pick = rng_.choice(len(wl), len(wl), replace=True)
            boots[b] = np.concatenate([wl[i] for i in pick]).mean()
        lo, hi = np.quantile(boots, [0.025, 0.975]) * 100
        ci_rows.append((lab, vals.mean() * 100, lo, hi, len(g)))
    fig, ax = plt.subplots(figsize=(10.5, 5))
    for i, (lab, m, lo, hi, n) in enumerate(ci_rows):
        sig = lo > 0 or hi < 0
        cc = "#d64545" if m > 0 else "#2e9e6b"
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=cc,
                    capsize=4, lw=1.4, markersize=7,
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.text(m, i + 0.28, f"{m:+.2f}%", ha="center", fontsize=9.5, color=cc,
                fontweight="bold" if sig else "normal")
    ax.set_yticks(range(len(ci_rows)))
    ax.set_yticklabels([f"{NAMES[r[0]]}  n={r[4]:,}" for r in ci_rows], fontsize=10)
    ax.axvline(0, color="#444441", lw=1.0)
    ax.invert_yaxis()
    ax.set_xlabel("20日超额收益 均值 %（块自助法 95% CI）")
    ax.set_title("统计显著性：置信区间横跨 0 即无统计优势", fontsize=12,
                 fontweight="bold", loc="left", pad=10)
    ax.grid(True, axis="x", color="#e8e8e8", lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "03_bootstrap_ci.png"), dpi=140, facecolor="white")
    plt.close(fig)

    # ---- 图5：分年度稳健性 ----
    ev["year"] = ev.date.dt.year
    big = [l for l in labs if (ev.label == l).sum() >= 400]
    piv = (ev[ev.label.isin(big)].groupby(["year", "label"], observed=True)
           .ex_sec_net20.median().unstack() * 100)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    v = np.nanmax(np.abs(piv.values))
    im = ax.imshow(piv.T, cmap=CMAP, aspect="auto", vmin=-v, vmax=v)
    ax.set_xticks(range(len(piv.index)))
    ax.set_xticklabels(piv.index, fontsize=9)
    ax.set_yticks(range(len(piv.columns)))
    ax.set_yticklabels([NAMES[c] for c in piv.columns], fontsize=10)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.iloc[i, j]
            if np.isfinite(val):
                ax.text(i, j, f"{val:+.1f}", ha="center", va="center", fontsize=8.5,
                        color="white" if abs(val) > v * 0.55 else "#26215C")
    ax.set_title("分年度中位超额（20日，相对板块，扣成本）—— 哪些年份有效",
                 fontsize=12, fontweight="bold", loc="left", pad=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "04_yearly.png"), dpi=140, facecolor="white")
    plt.close(fig)

    # ---- 图6：样本漏斗 ----
    fig, ax = plt.subplots(figsize=(10, 4.6))
    steps = [
        ("全市场复权标的", 5383, "#185FA5"),
        ("强势板块(≥20只,去重)", 181, "#378ADD"),
        ("板块强势日×成分股", 82648, "#5DCAA5"),
        ("回踩事件(去重前)", 82648, "#1D9E75"),
        ("20日非重叠", 30146, "#BA7517"),
        ("剔除涨停/停牌", 29548, "#854F0B"),
    ]
    steps[3] = ("回踩+个股强+板块强", 82648, "#1D9E75")
    ys = np.arange(len(steps))[::-1]
    for (name, n, cc), y in zip(steps, ys):
        ax.barh(y, n, color=cc, height=0.62, alpha=0.88)
        ax.text(n * 1.02, y, f"{n:,}", va="center", fontsize=10, color="#444441")
        ax.text(200, y, name, va="center", fontsize=10.5, color="white",
                fontweight="bold")
    ax.set_xscale("symlog")
    ax.set_xlim(0, 130000)
    ax.axis("off")
    ax.set_title("样本漏斗：从全市场到有效信号", fontsize=12, fontweight="bold",
                 loc="left", pad=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "05_funnel.png"), dpi=140, facecolor="white")
    plt.close(fig)

    print("\n=== 汇总表（20日超额，扣成本）===")
    for lab in labs:
        g = ev[ev.label == lab].ex_sec_net20.dropna()
        if len(g) < 30:
            continue
        print(f"  {lab} {NAMES[lab]:<12} n={len(g):>6,} "
              f"均值{g.mean()*100:+6.2f}% 中位{g.median()*100:+6.2f}% "
              f"胜率{(g>0).mean()*100:5.1f}% 盈亏比"
              f"{g[g>0].mean()/abs(g[g<0].mean()) if (g>0).any() and (g<0).any() else np.nan:.2f}")
    print("图输出 ->", FIG)


if __name__ == "__main__":
    main()
