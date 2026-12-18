"""形态识别案例图：真实 K 线 + 均线 + 量能 + 事件标注。"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"E:\00_programing\A股数据\research\pullback_strength"
OUTDIR = os.path.join(ROOT, "case_kline")
os.makedirs(OUTDIR, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

RED, GREEN = "#d64545", "#2e9e6b"
GRID = "#e8e8e8"

NAMES = {
    "A": "A 浅踩MA10", "B": "B 深踩MA20收回", "C": "C 缩量横盘",
    "D": "D 快速V反", "E": "E 破位MA20", "F": "F 反复缠绕",
    "G": "G 回落MA20上沿", "H": "H 放量回踩", "I": "I 常态量回踩",
    "X": "X 其他",
}
DESC = {
    "A": "缩量回踩，收盘贴住MA10（±3%），守住MA20",
    "B": "盘中跌破MA20超2%，长下影收回，当日放量",
    "C": "振幅收缩至前期的80%以内，均线间横盘，量能枯竭",
    "D": "前日跌超3.5%且放量，次日收复一半以上跌幅",
    "E": "收盘连续2日跌破MA20，趋势转弱",
    "F": "20日内6天以上贴近MA20（±2%），方向不明",
    "G": "回落至MA20上方3%以内，缩量，未破位",
    "H": "量比≥1.3，放量下行，收盘仍在MA20上",
    "I": "量比0.85~1.3，量能未明显收缩",
    "X": "未归入上述形态",
}


def load_one(code, market):
    p = os.path.join(ROOT, "01_data", "stock_hfq", market, f"{code}.parquet")
    df = pd.read_parquet(p).sort_values("date").reset_index(drop=True)
    df["ma10"] = df.close.rolling(10).mean()
    df["ma20"] = df.close.rolling(20).mean()
    df["ma60"] = df.close.rolling(60).mean()
    return df


def plot_case(ax_k, ax_v, df, i_t, days_high, title, ret_txt, sub):
    lo = max(0, i_t - 100)
    hi = min(len(df) - 1, i_t + 45)
    seg = df.iloc[lo:hi + 1].reset_index(drop=True)
    x = np.arange(len(seg))
    o = seg.open.values
    c = seg.close.values
    h = seg.high.values
    l = seg.low.values
    v = seg.volume.values

    for k in range(len(seg)):
        up = c[k] >= o[k]
        col = RED if up else GREEN
        ax_k.vlines(x[k], l[k], h[k], color=col, lw=0.7, alpha=0.9)
        body_lo = min(o[k], c[k])
        bh = max(abs(c[k] - o[k]), (h[k] - l[k]) * 0.012)
        ax_k.add_patch(Rectangle((x[k] - 0.32, body_lo), 0.64, bh,
                                 facecolor=col, edgecolor=col, lw=0.4,
                                 alpha=0.85 if not up else 1.0))

    ax_k.plot(x, seg.ma10.values, color="#378ADD", lw=1.1, label="MA10")
    ax_k.plot(x, seg.ma20.values, color="#BA7517", lw=1.2, label="MA20")
    ax_k.plot(x, seg.ma60.values, color="#7F77DD", lw=1.3, label="MA60")

    it = i_t - lo
    ih = it - int(days_high)
    ax_k.axvspan(ih, it, color="#888780", alpha=0.13, lw=0)

    ax_k.annotate("", xy=(it, l[it]), xytext=(it, h[it]),
                  arrowprops=dict(arrowstyle="-", color="#A32D2D", lw=1.6, alpha=0.9))
    ax_k.scatter([it], [c[it]], marker="v", s=90, color="#A32D2D",
                 zorder=6, edgecolor="white", linewidth=0.8)
    ax_k.scatter([ih], [c[ih]], marker="^", s=80, color="#3C3489",
                 zorder=6, edgecolor="white", linewidth=0.8)

    ax_k.text(ih, c[ih] * 1.035, f"阶段高点 {df.date.iloc[i_t-days_high].strftime('%m-%d')}",
              fontsize=8.5, color="#3C3489", ha="center")
    ax_k.annotate("信号日 T（T+1 开盘买入）", xy=(it, c[it]),
                  xytext=(it + 10, min(c[it] * 0.82, seg.ma60.values[it] * 0.86)),
                  fontsize=8.5, color="#A32D2D",
                  bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5),
                  arrowprops=dict(arrowstyle="->", color="#A32D2D", lw=1.0))

    ax_k.set_xlim(-1, len(seg))
    ax_k.grid(True, color=GRID, lw=0.6, alpha=0.8)
    ax_k.set_axisbelow(True)
    for s in ["top", "right"]:
        ax_k.spines[s].set_visible(False)
    ax_k.spines["left"].set_color("#B4B2A9")
    ax_k.spines["bottom"].set_color("#B4B2A9")
    ax_k.set_xticks([])
    ax_k.set_ylabel("价格（后复权）", fontsize=9, color="#5F5E5A")
    ax_k.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
    ax_k.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=12)
    ax_k.text(0.0, 1.015, sub, transform=ax_k.transAxes, fontsize=9, color="#5F5E5A")
    ax_k.text(1.0, 1.015, ret_txt, transform=ax_k.transAxes, fontsize=10,
              color="#A32D2D" if ret_txt.startswith("20日 -") else "#1D9E75",
              ha="right", fontweight="bold")

    colors = [RED if c[k] >= o[k] else GREEN for k in range(len(seg))]
    ax_v.bar(x, v / 1e6, color=colors, width=0.66, alpha=0.7)
    ax_v.axvspan(ih, it, color="#888780", alpha=0.13, lw=0)
    ax_v.set_xlim(-1, len(seg))
    ax_v.grid(True, color=GRID, lw=0.6, alpha=0.8)
    ax_v.set_axisbelow(True)
    for s in ["top", "right"]:
        ax_v.spines[s].set_visible(False)
    ax_v.spines["left"].set_color("#B4B2A9")
    ax_v.spines["bottom"].set_color("#B4B2A9")
    ax_v.set_ylabel("成交量(百万股)", fontsize=9, color="#5F5E5A")
    tick = np.linspace(0, len(seg) - 1, 7).astype(int)
    ax_v.set_xticks(tick)
    ax_v.set_xticklabels([seg.date.iloc[t].strftime("%y-%m") for t in tick], fontsize=8)


def pick_cases(ev, per_label=2, ymin=2022):
    own = pd.read_parquet(os.path.join(ROOT, "01_data", "stock_sector.parquet"))
    nm = dict(zip(own.code, own.stock_name))
    mkt = dict(zip(own.code, own.market))
    picks = []
    for lab, g in ev.groupby("label"):
        g = g[g.date.dt.year >= ymin].copy()
        if not len(g):
            continue
        mid = g.dd.median()
        g["score"] = (g.dd - mid).abs() + (g.days_since_high - 6).abs() * 0.004
        for _, r in g.sort_values("score").head(per_label).iterrows():
            picks.append((lab, r, nm.get(r.code, ""), mkt.get(r.code, "SH")))
    return picks


def main():
    ev = pd.read_parquet(os.path.join(ROOT, "02_build", "event_returns.parquet"))
    src = pd.read_parquet(os.path.join(ROOT, "02_build", "pullback_events.parquet"))
    keep = ["date", "code", "dd", "days_since_high", "volratio",
            "sector_name", "rs", "rank_in_sector"]
    ev = ev.merge(src[keep], on=["date", "code"], how="left")
    picks = pick_cases(ev)
    print(f"选出 {len(picks)} 个案例")

    sheets = []
    for lab, r, name, market in picks:
        df = load_one(r.code, market)
        idx = df.index[df.date == r.date]
        if not len(idx):
            continue
        i_t = int(idx[0])
        if i_t < 80 or i_t + 42 >= len(df):
            continue
        r20 = r.get("ret20", np.nan)
        title = f"{r.code} {name}　{NAMES[lab]}"
        ret_txt = f"20日 {r20*100:+.1f}%" if np.isfinite(r20) else ""
        sub = (f"{r.sector_name}　信号日 {r.date.strftime('%Y-%m-%d')}　"
               f"回撤 {r.dd*100:.1f}%　量比 {r.volratio:.2f}　{DESC[lab]}")
        fig, (axk, axv) = plt.subplots(
            2, 1, figsize=(11.5, 6.6), sharex=True,
            gridspec_kw={"height_ratios": [3.4, 1], "hspace": 0.05})
        plot_case(axk, axv, df, i_t, r.days_since_high, title, ret_txt, sub)
        fig.subplots_adjust(left=0.065, right=0.985, top=0.90, bottom=0.09)
        fn = os.path.join(OUTDIR, f"{lab}_{r.code}_{r.date.strftime('%Y%m%d')}.png")
        fig.savefig(fn, dpi=130, facecolor="white")
        plt.close(fig)
        sheets.append((lab, fn))
        print(f"  {lab} {r.code} {name} {r.date.date()}")

    print(f"\n完成 {len(sheets)} 张 -> {OUTDIR}")


if __name__ == "__main__":
    main()
