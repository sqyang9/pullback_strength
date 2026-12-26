#!/usr/bin/env python3
"""Extra daily section: 「平台突破后站稳跟随」v2 (shadow watch, K-line required).

Does NOT touch the frozen three-pattern files (signals.py / daily_scan.py / build_report.py).
Appends an idempotent extra section (with base64-embedded K-line PNGs) to report.md and
report.html inside the target run directory, and writes psf_result.json.

Usage:
  python -X utf8 -B platform_stand_follow.py --run <run_dir> [--bars <qfq_parquet_dir>]
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
KDATA = REPO.parents[1] / "kdata"
QFQ_CACHE = REPO / "research-v2" / "local_runs" / "qfq"
PSF_DIR = REPO / "platform_stand_follow_20261225"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import signals as S  # noqa: E402

MD_START = "<!-- PSF_V2_START -->"
MD_END = "<!-- PSF_V2_END -->"
HTML_START = "<!-- PSF_V2_HTML_START -->"
HTML_END = "<!-- PSF_V2_HTML_END -->"

MAX_CHARTS = 8
MIN_FILL_CHARTS = 4

_BARS_DIR: str | None = None
_CUT: pd.Timestamp | None = None
_RECENT_START: pd.Timestamp | None = None
_MKT_RET20: dict[pd.Timestamp, float] | None = None


def setup_cjk_font() -> None:
    from matplotlib import font_manager

    for fp in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ):
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK JP",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def load_qfq_local(sym: str, cut: pd.Timestamp, bars_dir: str | None) -> pd.DataFrame | None:
    if bars_dir:
        p = Path(bars_dir) / f"{sym}.parquet"
        if not p.is_file():
            return None
        df = pd.read_parquet(p)
        df = df.loc[df["date"] <= cut].reset_index(drop=True)
        return df if len(df) >= 200 else None

    p = KDATA / "parquet" / "day" / "none" / sym[:2].upper() / f"{sym[2:]}.parquet"
    fac_p = QFQ_CACHE / f"{sym}.json"
    if not p.is_file() or not fac_p.is_file():
        return None
    cols = ["datetime", "open", "high", "low", "close", "volume"]
    raw = pd.read_parquet(p, columns=cols).rename(columns={"datetime": "day"})
    raw["day"] = pd.to_datetime(raw["day"]).dt.normalize()
    raw = raw.loc[raw["day"] <= cut].sort_values("day")
    if raw["day"].duplicated().any():
        raw = raw.drop_duplicates("day", keep="last")
    raw = raw.loc[raw["volume"] > 0].reset_index(drop=True)
    if len(raw) < 200:
        return None
    prices = raw[cols[1:]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or prices.min() <= 0:
        return None
    fac = json.loads(fac_p.read_text(encoding="utf8"))["rows"]
    df = S.qfq_df(raw, fac, min_bars=200)
    if df is None or not len(df):
        return None
    scale = float(raw["close"].iloc[-1]) / float(df["close"].iloc[-1])
    if not np.isclose(scale, 1.0, rtol=1e-12):
        df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]] * scale
    return df.reset_index(drop=True)


def env_tier(breadth60: float, mkt_ret20: float) -> tuple[str, str, float, bool]:
    """Return (code, label, risk_budget_pct, low_breadth_div)."""
    if np.isfinite(breadth60) and np.isfinite(mkt_ret20):
        if breadth60 > 0.9 or (breadth60 > 0.8 and mkt_ret20 > 0.10):
            return "S", "S 尾风", 0.25, False
        if breadth60 > 0.8:
            return "A", "A breadth>0.8其余", 0.125, False
        if breadth60 <= 0.6 and mkt_ret20 > 0.05:
            low_div = bool(breadth60 <= 0.3)
            label = "B 低breadth反弹（极小样本，保守按C观察）" if low_div else "B 低breadth反弹"
            return "B", label, (0.0 if low_div else 0.125), low_div
    return "C", "C 其余（只观察记账，不做）", 0.0, False


def _init(bars_dir: str | None, cut: pd.Timestamp, recent_start: pd.Timestamp, mkt_ret20: dict):
    global _BARS_DIR, _CUT, _RECENT_START, _MKT_RET20
    _BARS_DIR = bars_dir
    _CUT = cut
    _RECENT_START = recent_start
    _MKT_RET20 = mkt_ret20


def _build_record(sym, df, t0, d, piv, box60, ret60, nlim20, vol_base, vol3, min_w, max_w,
                  is_first, dedup_ok, status, mkt_ret20_map):
    o, h, l, c, v = (df[k].values.astype(float) for k in ("open", "high", "low", "close", "volume"))
    dates = df["date"].values
    dt = pd.Timestamp(dates[d])
    close = float(c[d])
    width = (close - piv) / close
    vol_r = float(vol3[d] / vol_base) if vol_base > 0 else np.nan
    ret20 = float(c[d] / c[d - 20] - 1.0) if d >= 20 else np.nan
    amt20 = float(np.mean(c[d - 19:d + 1] * v[d - 19:d + 1])) if d >= 19 else np.nan
    mret = mkt_ret20_map.get(dt, np.nan)
    rs20 = float(ret20 - mret) if np.isfinite(ret20) and np.isfinite(mret) else np.nan
    score = (
        int(np.isfinite(ret20) and ret20 >= 0.15)
        + int(np.isfinite(vol_r) and 0.95 <= vol_r <= 2.0)
        + int(min_w >= 0.02)
        + int(np.isfinite(amt20) and amt20 <= 1.15e8)
        + int(ret60 <= 0.10)
    )
    return dict(
        sym=sym,
        status=status,
        date=str(dt.date()),
        t0_date=str(pd.Timestamp(dates[t0]).date()),
        age=int(d - t0),
        close=close,
        close_now=float(c[-1]),
        pivot=float(piv),
        width=float(width),
        width_now=float((c[-1] - piv) / c[-1]),
        min_width_since=float(min_w),
        max_width_since=float(max_w),
        box60=float(box60),
        ret60=float(ret60),
        nlim20=int(nlim20),
        vol_r=vol_r,
        ret20=ret20,
        rs20=rs20,
        amt20_yi=float(amt20 / 1e8) if np.isfinite(amt20) else np.nan,
        checklist=int(score),
        is_first=bool(is_first),
        dedup_ok=bool(dedup_ok),
        above_pivot_now=bool(np.all(c[t0:] > piv)),
        price_stop_ref=round(close * 0.92, 4),
        logic_weak_ref=round(close * 0.98, 4),
        mfe3_ref=round(close * 1.03, 4),
        mfe5_ref=round(close * 1.05, 4),
        time10_ref=round(close * 1.02, 4),
    )


def _scan_one(sym: str):
    df = load_qfq_local(sym, _CUT, _BARS_DIR)
    if df is None:
        return None
    dates = df["date"].values
    n = len(df)
    is_to_cut = pd.Timestamp(dates[-1]) == _CUT
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    v = df["volume"].values.astype(float)
    rets = np.zeros(n)
    rets[1:] = c[1:] / c[:-1] - 1.0
    nlim20 = pd.Series((rets > 0.095).astype(float)).rolling(20).sum().values
    P = pd.Series(h).shift(1).rolling(60).max().values
    vol3 = pd.Series(v).rolling(3).mean().values

    # Check frozen platform balanced confirmations (same caliber as panel script)
    conf: dict[int, int] = {}
    for cand in S.platform_candidates(df, sym):
        if (
            cand["box60"] <= 0.5
            and cand["ret60_pre"] <= 0.3
            and cand["nlim20"] < 2
            and 0.03 <= cand["width"] < 0.06
            and cand["vol3"] <= 0.95
            and cand["tr5_pre"] <= 0.70
            and cand["atr5_20"] <= 0.85
        ):
            t0_c = int(cand["t0"])
            if t0_c not in conf or int(cand["t1"]) < conf[t0_c]:
                conf[t0_c] = int(cand["t1"])

    anchor = np.zeros(n, bool)
    anchor[1:] = (c[1:] > P[1:]) & (c[:-1] <= P[:-1])

    last_trig_d = -10**9
    new_today = []
    in_window = []
    recent_trigs = []
    near_watch = []

    for t0 in np.where(anchor)[0]:
        t0 = int(t0)
        if t0 < 85 or dates[t0] < np.datetime64("2009-01-01"):
            continue
        box60 = float(h[t0 - 60:t0].max() / l[t0 - 60:t0].min() - 1.0)
        ret60 = float(c[t0] / c[t0 - 60] - 1.0)
        if box60 > 0.30 or ret60 > 0.20 or nlim20[t0] >= 2:
            continue
        piv = float(P[t0])
        vol_base = float(v[t0 - 20:t0].mean())
        if vol_base <= 0:
            continue
        conf_day = conf.get(t0, -1)

        min_w = 1.0
        max_w = -1.0
        closes_below = 0
        first_hit_d = None
        first_hit_counted = False

        # Walk age 0..9 (only need older triggers within ~40 bars for 20d dedup)
        end_d = min(t0 + 9, n - 1)
        for d in range(t0, end_d + 1):
            w = float((c[d] - piv) / c[d])
            below_before = closes_below
            if c[d] <= piv:
                closes_below += 1
            min_w = min(min_w, w)
            max_w = max(max_w, w)
            already_conf = bool(conf_day >= 0 and d >= conf_day)
            age = d - t0

            if (
                5 <= age <= 9
                and 0.04 <= w < 0.06
                and below_before == 0
                and c[d] > piv
                and not already_conf
            ):
                if first_hit_d is None:
                    first_hit_d = d
                    dedup_ok = (d - last_trig_d) > 20
                    if dedup_ok:
                        last_trig_d = d
                        first_hit_counted = True
                    if is_to_cut and d == n - 1 and dedup_ok:
                        new_today.append(
                            _build_record(sym, df, t0, d, piv, box60, ret60, nlim20[t0],
                                          vol_base, vol3, min_w, max_w, True, True,
                                          "今日新触发", _MKT_RET20)
                        )
                    elif dedup_ok and pd.Timestamp(dates[d]) >= _RECENT_START:
                        rec = _build_record(sym, df, t0, d, piv, box60, ret60, nlim20[t0],
                                            vol_base, vol3, min_w, max_w, True, True,
                                            "近15日触发", _MKT_RET20)
                        rec["age_now"] = int((n - 1) - t0) if is_to_cut else None
                        recent_trigs.append(rec)
                elif is_to_cut and d == n - 1 and first_hit_counted:
                    in_window.append(
                        _build_record(sym, df, t0, d, piv, box60, ret60, nlim20[t0],
                                      vol_base, vol3, min_w, max_w, False, True,
                                      "窗口内跟踪", _MKT_RET20)
                    )

        # Near-watch on cut day: never broke pivot, age 3..9, not yet triggered & not confirmed, width 2.5%..7.5%
        if is_to_cut and first_hit_d is None and closes_below == 0:
            d = n - 1
            age = d - t0
            already_conf = bool(conf_day >= 0 and d >= conf_day)
            if 3 <= age <= 9 and not already_conf:
                w = float((c[d] - piv) / c[d])
                if 0.025 <= w < 0.075:
                    near_watch.append(
                        _build_record(sym, df, t0, d, piv, box60, ret60, nlim20[t0],
                                      vol_base, vol3, min_w, max_w, False, False,
                                      "临近观察(未触发)", _MKT_RET20)
                    )

    return new_today, in_window, recent_trigs, near_watch


def downgrade_tags(r: dict, env_code: str) -> list[str]:
    tags = []
    vr = r.get("vol_r", np.nan)
    if np.isfinite(vr) and vr <= 0.95:
        tags.append("缩量(≤0.95)")
    if np.isfinite(vr) and vr > 2.0 and env_code != "S":
        tags.append("过量(>2非S)")
    if r.get("min_width_since", 1.0) < 0.01:
        tags.append("贴线(<1%)")
    rs = r.get("rs20", np.nan)
    if np.isfinite(rs) and rs > 0.15:
        tags.append("独强(RS>15pp)")
    amt = r.get("amt20_yi", np.nan)
    if np.isfinite(amt) and amt > 2.38:
        tags.append("大额(>2.38亿)")
    return tags


def load_ref_stats() -> dict:
    ref = {}
    ind_p = PSF_DIR / "platform_indicators_stats.csv"
    if ind_p.is_file():
        ind = pd.read_csv(ind_p)
        for label in ("全期", "2017后"):
            row = ind[(ind["indicator"] == "形态本身(全部)") & (ind["bin"] == label)]
            if len(row):
                d = row.iloc[0]
                ref[f"ind_{label}"] = dict(
                    n=int(d["n"]),
                    p_pos=float(d["p_fwd20_pos"]),
                    p10=float(d["p_mfe10"]),
                    p20=float(d["p_mfe20"]),
                    r20=float(d["r20_mean"]),
                    r20_win=float(d["r20_win"]),
                )
    ex_p = PSF_DIR / "platform_exit4_stats.csv"
    if ex_p.is_file():
        ex = pd.read_csv(ex_p)
        for key, lab in [("all", "四种全开"), ("A", "四种全开 A级"), ("C", "四种全开 C级")]:
            row = ex[ex["label"] == lab]
            if len(row):
                d = row.iloc[0]
                ref[f"exit4_{key}"] = dict(
                    n=int(d["n"]),
                    exp_R=float(d["exp_R"]),
                    win=float(d["win"]),
                    hold_mean=float(d["hold_mean"]),
                    tail_cap10=float(d["tail_capture10"]),
                )
    se_p = PSF_DIR / "platform_stable_expectancy_stats.csv"
    if se_p.is_file():
        se = pd.read_csv(se_p)
        for key, lab in [("nonC", "非C(S+A+B)"), ("C", "C级"), ("all", "全池v2")]:
            row = se[se["gate"] == lab]
            if len(row):
                d = row.iloc[0]
                ref[f"se_{key}"] = dict(
                    n=int(d["n"]),
                    days=int(d["days"]),
                    exp_R=float(d["exp_R"]),
                    date_eq_R=float(d["date_eq_R"]),
                    cap3_R=float(d["cap3_R"]),
                    ex_wave_R=float(d["ex_wave_R"]),
                )
    return ref


def draw_psf_chart(r: dict, df: pd.DataFrame, out_path: Path, env_code: str, env_label: str,
                   breadth: float, mkt_ret20: float, tags: list[str]) -> None:
    sub = df.tail(100).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11.8, 5.2))
    for i, row in sub.iterrows():
        col = "#c0392b" if row.close >= row.open else "#1e8449"
        ax.plot([i, i], [row.low, row.high], color=col, lw=0.9)
        body = abs(row.close - row.open)
        ax.add_patch(Rectangle((i - 0.35, min(row.open, row.close)), 0.7, body if body > 0 else 0.01,
                               facecolor=col, edgecolor=col, lw=0.4))

    piv = r["pivot"]
    band_lo, band_hi = piv / 0.96, piv / 0.94
    ax.axhspan(band_lo, band_hi, color="#f9e79f", alpha=0.48, label=f"宽度4–6%带 ({band_lo:.2f}–{band_hi:.2f})")
    ax.axhline(piv, color="#2471a3", ls="--", lw=1.4, label=f"pivot / 结构失效 {piv:.2f}")
    ref_close = r["close"]
    stop8 = r["price_stop_ref"]
    ax.axhline(stop8, color="#c0392b", ls=":", lw=1.2, label=f"价格止损参考-8% {stop8:.2f}")

    # Annotate t0 (below bar) and trigger date (above bar) so they never overlap
    y_min, y_max = float(sub["low"].min()), float(sub["high"].max())
    y_lo = min(y_min, stop8, piv)
    y_hi = max(y_max, band_hi)
    span = max(y_hi - y_lo, 0.01)
    ax.set_ylim(y_lo - span * 0.16, y_hi + span * 0.20)
    date_strs = sub["date"].dt.strftime("%Y-%m-%d").tolist()
    if r["t0_date"] in date_strs:
        tx = date_strs.index(r["t0_date"])
        ty_low = float(sub.loc[tx, "low"])
        tc = float(sub.loc[tx, "close"])
        ax.annotate(f"t0突破 {r['t0_date'][5:]}\n收{tc:.2f}",
                    xy=(tx, ty_low), xytext=(-14, -26), textcoords="offset points",
                    ha="right" if tx > len(sub) * 0.7 else "center", va="top",
                    fontsize=8.2, color="#7d3c98", fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="#7d3c98", alpha=0.88, pad=1.8),
                    arrowprops=dict(arrowstyle="->", color="#7d3c98", lw=1.0))
    if r["date"] in date_strs:
        dx = date_strs.index(r["date"])
        dy_hi = float(sub.loc[dx, "high"])
        dc = float(sub.loc[dx, "close"])
        is_trig = r["status"] in ("今日新触发", "近15日触发", "窗口内跟踪")
        vcol = "#e67e22" if is_trig else "#7f8c8d"
        ax.axvline(dx, color=vcol, ls="-.", lw=1.1, alpha=0.8)
        label_txt = f"{r['status']} {r['date'][5:]}\nage{r['age']} 收{dc:.2f} 宽{r['width']:.1%}"
        ax.annotate(label_txt, xy=(dx, dy_hi), xytext=(-6, 16),
                    textcoords="offset points", ha="right" if dx > len(sub) * 0.65 else "center",
                    va="bottom", fontsize=8.3, color="#b7410e" if is_trig else "#555", fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor=vcol, alpha=0.90, pad=2),
                    arrowprops=dict(arrowstyle="->", color=vcol, lw=1.0))

    ticks = list(range(0, len(sub), 10))
    if len(sub) - 1 not in ticks:
        ticks.append(len(sub) - 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([date_strs[t][5:] for t in ticks], fontsize=8)
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8.2, loc="upper left")

    tag_str = "；".join(tags) if tags else "无降级"
    title = (
        f"[站稳跟随v2·{r['status']}] {r['sym'][2:]} {r['name']} | "
        f"环境:{env_code} (b60={breadth:.0%}, m20={mkt_ret20:+.1%}) | "
        f"清单{r['checklist']}/5 | box{r['box60']:.1%} ret60={r['ret60']:+.1%}"
    )
    subtitle = (
        f"参考价{ref_close:.2f}(触发日收盘，实盘按次日开盘重算) · 逻辑弱线-2%={r['logic_weak_ref']:.2f} · "
        f"时间/逻辑+3%={r['mfe3_ref']:.2f} · 量比{r['vol_r']:.2f} · RS20={r['rs20']*100:+.1f}pp · {tag_str}"
    )
    ax.set_title(title + "\n" + subtitle, fontsize=9.8, loc="left")
    ax.set_xlim(-1.5, len(sub) + 1.5)
    fig.text(
        0.01, 0.008,
        "口径一主观挑选·影子记账（不混冻结三本账）。四种退出事先定义：价格-8%(最后防线)/结构收盘≤pivot/时间第5·10日未展开/逻辑前5日连2收<-2%且未摸+3%；无止盈封顶。",
        fontsize=8.0, color="#444",
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.11)
    fig.savefig(out_path, dpi=135)
    plt.close(fig)


def _fmt_pct(v, signed=False):
    if v is None or not np.isfinite(v):
        return "-"
    return f"{v:+.1%}" if signed else f"{v:.1%}"


def _fmt_num(v, fmt=".2f"):
    if v is None or not np.isfinite(v):
        return "-"
    return format(v, fmt)


def _strip_block(text: str, start: str, end: str) -> str:
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end) + r"\n?", re.S)
    return pattern.sub("", text)


def _md_to_html_fragment(md: str, out_dir: Path, chart_files: list[str]) -> str:
    body = md
    for fn in chart_files:
        p = out_dir / fn
        if p.is_file():
            b64 = base64.b64encode(p.read_bytes()).decode()
            img_tag = f'<img src="data:image/png;base64,{b64}" style="max-width:100%">'
            body = re.sub(rf"!\[[^\]]*\]\({re.escape(fn)}\)", img_tag, body)
    lines, out_html, in_table = body.split("\n"), [], False
    for ln in lines:
        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            if not in_table:
                out_html.append('<table border="1" cellspacing="0" cellpadding="4" style="border-collapse:collapse;font-size:13px">')
                in_table = True
            out_html.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out_html.append("</table>")
            in_table = False
        if ln.startswith("## "):
            out_html.append(f"<h2>{html.escape(ln[3:])}</h2>")
        elif ln.startswith("### "):
            out_html.append(f"<h3>{html.escape(ln[4:])}</h3>")
        elif ln.startswith("<img"):
            out_html.append(ln)
        elif ln.startswith("- "):
            out_html.append(f"<p style='margin:2px 0'>• {html.escape(ln[2:]).replace('**', '')}</p>")
        elif ln.strip():
            out_html.append(f"<p>{html.escape(ln).replace('**', '')}</p>")
    if in_table:
        out_html.append("</table>")
    return "\n".join(out_html)


def run_for_dir(run_dir: Path, bars_dir: str | None = None, workers: int = 8) -> dict:
    setup_cjk_font()
    scan = json.loads((run_dir / "scan_result.json").read_text(encoding="utf8"))
    cut_str = scan["cut"]
    cut = pd.Timestamp(cut_str)
    meta = json.loads((run_dir / "input.json").read_text(encoding="utf8"))
    names = dict(meta["names"])
    syms = sorted(names)

    mkt = pd.read_csv(run_dir / "market.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    mkt["mkt_ret20"] = mkt["idx"] / mkt["idx"].shift(20) - 1.0
    mkt_sub = mkt[mkt["date"] <= cut].reset_index(drop=True)
    recent_start = pd.Timestamp(mkt_sub["date"].iloc[-15] if len(mkt_sub) >= 15 else mkt_sub["date"].iloc[0])
    last_mkt = mkt_sub.iloc[-1]
    breadth60 = float(last_mkt["breadth60"])
    mkt_ret20 = float(last_mkt["mkt_ret20"]) if np.isfinite(last_mkt["mkt_ret20"]) else np.nan
    env_code, env_label, risk_pct, low_div = env_tier(breadth60, mkt_ret20)
    mkt_ret20_map = dict(zip(mkt_sub["date"], mkt_sub["mkt_ret20"]))

    new_today, in_window, recent_trigs, near_watch = [], [], [], []
    with Pool(workers, initializer=_init, initargs=(bars_dir, cut, recent_start, mkt_ret20_map)) as pool:
        for res in pool.imap_unordered(_scan_one, syms, chunksize=32):
            if res is None:
                continue
            nt, iw, rt, nw = res
            new_today.extend(nt)
            in_window.extend(iw)
            recent_trigs.extend(rt)
            near_watch.extend(nw)

    def enrich(rows):
        for r in rows:
            r["name"] = names.get(r["sym"], "")
            r["tags"] = downgrade_tags(r, env_code)
            w_ref = r["width"] if r["width"] > 0 else np.nan
            r["shadow_pos_pct"] = (risk_pct / w_ref) if (risk_pct > 0 and np.isfinite(w_ref)) else 0.0
            r["shadow_pos_pct"] = min(r["shadow_pos_pct"], 15.0)
        return rows

    new_today = sorted(enrich(new_today), key=lambda r: (-r["checklist"], len(r["tags"]), abs(r["width"] - 0.05)))
    in_window = sorted(enrich(in_window), key=lambda r: (-r["checklist"], len(r["tags"]), abs(r["width"] - 0.05)))
    recent_trigs = sorted(enrich(recent_trigs), key=lambda r: (r["date"], -r["checklist"], r["sym"]))
    near_watch = sorted(enrich(near_watch), key=lambda r: (abs(r["width"] - 0.05), abs(r["age"] - 5), -r["checklist"]))

    # Remove stale psf_kline_*.png before writing fresh ones
    for old_png in run_dir.glob("psf_kline_*.png"):
        old_png.unlink()

    # Mandatory K-line charts: all new_today (cap MAX_CHARTS), fill up to MIN_FILL_CHARTS
    chart_picks = []
    seen = set()
    for pool_list in (new_today, in_window, list(reversed([r for r in recent_trigs if r["above_pivot_now"]]))):
        for r in pool_list:
            if r["sym"] in seen:
                continue
            if pool_list is not new_today and len(chart_picks) >= MIN_FILL_CHARTS:
                break
            if len(chart_picks) >= MAX_CHARTS:
                break
            chart_picks.append(r)
            seen.add(r["sym"])
    if not chart_picks:
        for r in near_watch[:2]:
            if r["sym"] not in seen:
                chart_picks.append(r)
                seen.add(r["sym"])

    chart_files = []
    for r in chart_picks:
        df = load_qfq_local(r["sym"], cut, bars_dir)
        if df is None:
            continue
        fn = f"psf_kline_{r['sym']}.png"
        draw_psf_chart(r, df, run_dir / fn, env_code, env_label, breadth60, mkt_ret20, r["tags"])
        chart_files.append(fn)

    ref = load_ref_stats()
    pos_rule = (
        f"按环境分级参考风险预算 {risk_pct:.3f}% 账户，仓位=风险÷结构距离（单仓≤15%、每日≤3笔、最多8仓、总仓≤80%）。"
        if risk_pct > 0
        else "当前环境风险预算 = 0%（只观察记账，不上机械仓位）。"
    )

    def fmt_row(r, show_status=False):
        tag_s = "；".join(r["tags"]) if r["tags"] else "无"
        pos_s = f"{r['shadow_pos_pct']:.1f}%" if risk_pct > 0 else "0%"
        rs_s = "-" if not np.isfinite(r["rs20"]) else f"{r['rs20']*100:+.1f}pp"
        base = (
            f"| {r['date'][5:]} | {r['sym'][2:]} {r['name']} | age{r['age']} | "
            f"{r['close']:.2f} | {r['pivot']:.2f} | {r['width']:.1%} | "
            f"{r['checklist']}/5 | {_fmt_num(r['vol_r'])} | {rs_s} | "
            f"{r['price_stop_ref']:.2f} | {pos_s} | {tag_s} |"
        )
        if show_status:
            st = "存活" if r["above_pivot_now"] else "已收破pivot(失效)"
            if r["above_pivot_now"] and (r.get("age_now") or 0) > 9:
                st = "存活(已过age9窗口)"
            ret_now = r["close_now"] / r["close"] - 1.0
            return (
                f"| {r['date'][5:]} | {r['sym'][2:]} {r['name']} | age{r['age']} | "
                f"{r['close']:.2f}→{r['close_now']:.2f}({ret_now:+.1%}) | {r['pivot']:.2f} | "
                f"{r['checklist']}/5 | {st} |"
            )
        return base

    hdr = (
        "| 触发日 | 标的 | 站稳 | 收盘(参考) | pivot/结构失效 | 宽度 | 清单分 | 量比 | RS20 | 价格-8%参考 | 影子仓位 | 降级标记 |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    )
    new_tbl = "\n".join(fmt_row(r) for r in new_today) if new_today else "| - | 今日无新触发 | - | - | - | - | - | - | - | - | - | - |"
    win_tbl = "\n".join(fmt_row(r) for r in in_window[:12]) if in_window else "| - | 无 | - | - | - | - | - | - | - | - | - | - |"
    rec_tbl = (
        "\n".join(fmt_row(r, show_status=True) for r in recent_trigs[-20:])
        if recent_trigs
        else "| - | 近15日无新触发 | - | - | - | - | - |"
    )
    near_tbl = (
        "\n".join(fmt_row(r) for r in near_watch[:8])
        if near_watch
        else "| - | 无 | - | - | - | - | - | - | - | - | - | - |"
    )

    ref_lines = []
    if "ind_全期" in ref and "ind_2017后" in ref:
        a, b = ref["ind_全期"], ref["ind_2017后"]
        ref_lines.append(
            f"- 形态本身 20 日空间（本地全量复跑）：全期 n={a['n']:,}，收盘>0 占 {a['p_pos']:.1%}、"
            f"摸+10% {a['p10']:.1%}、摸+20% {a['p20']:.1%}、R20 {a['r20']:+.2f}（胜率 {a['r20_win']:.1%}）；"
            f"2017后 n={b['n']:,}，收盘>0 占 {b['p_pos']:.1%}、摸+10% {b['p10']:.1%}、R20 {b['r20']:+.2f}。"
        )
    if "exit4_all" in ref:
        e_all = ref["exit4_all"]
        e_a = ref.get("exit4_A", {})
        e_c = ref.get("exit4_C", {})
        ref_lines.append(
            f"- 四种退出全开（20 日无止盈封顶，扣摩擦 0.30%）：全池期望 {e_all['exp_R']:+.2f}R（胜率 {e_all['win']:.1%}、均持 {e_all['hold_mean']:.1f}日）；"
            f"A级 {e_a.get('exp_R', float('nan')):+.2f}R vs C级 {e_c.get('exp_R', float('nan')):+.2f}R。"
        )
    if "se_nonC" in ref and "se_C" in ref:
        sn, sc = ref["se_nonC"], ref["se_C"]
        ref_lines.append(
            f"- 去扎堆/剔波次稳定期望：非C（S+A+B）原始 {sn['exp_R']:+.2f}R、按日等权 {sn['date_eq_R']:+.3f}R、"
            f"每日限3笔 {sn['cap3_R']:+.3f}R、剔三波普涨 {sn['ex_wave_R']:+.3f}R；"
            f"C级原始 {sc['exp_R']:+.3f}R、剔三波 {sc['ex_wave_R']:+.3f}R（C级不做）。"
        )
    if not ref_lines:
        ref_lines.append("- 历史参考统计表尚未在本地生成（可先运行 platform_stand_follow_20261225/ 复跑脚本）。")

    chart_md = "\n".join(f"![站稳跟随K线]({fn})" for fn in chart_files) if chart_files else "（本期无可绘制标的）"

    md_section = f"""{MD_START}
## 额外关注：平台突破后站稳跟随（v2 冻结候选 · 影子记账）

> 原盘前报告（三形态 + 三本账）保持不变。本节为额外关注形态（口径一主观挑选，影子记账不混冻结账，不构成买卖指令）。
> 冻结 v2 定义：t0 首次收盘破前 60 日高 pivot；box60≤30%、ret60≤20%、近 20 日涨停<2；age∈[5,9]、宽度=(收盘−pivot)/收盘∈[4%,6%)、突破以来从未收破 pivot、未走出冻结平台均衡确认、同股 20 日去重（不要求回踩/缩量/波动收缩）。1h 扩大筛实测净增益=0，维持日线口径。

**环境联合分级：{env_label}（breadth60={breadth60:.1%}，等权市场前20日={mkt_ret20:+.1%}）。{pos_rule}**
今日新触发：**{len(new_today)}** 只；窗口内跟踪（age5–9 仍处 4–6% 带内、非今日首触发）：**{len(in_window)}** 只；近 15 个交易日新触发：**{len(recent_trigs)}** 只；临近观察（未触发）：**{len(near_watch)}** 只。

### 今日新触发（v2 冻结口径：每锚点首触发 + 同股 20 日去重）
{hdr}
{new_tbl}

### 窗口内持续跟踪（非今日首触发，展示前 12 只）
{hdr}
{win_tbl}

### 近 15 个交易日新触发回顾（展示最近 20 只）
| 触发日 | 标的 | 触发age | 触发收→现价 | pivot | 清单分 | 当前状态 |
|---|---|---|---:|---:|---:|---|
{rec_tbl}

### 临近观察（未触发：age3–9、未破 pivot、宽度 2.5%–7.5%，前 8 只）
{hdr}
{near_tbl}

### 必配 K 线图（买点参考 / pivot / 4–6% 宽度带 / -8% 价格止损 / 环境分级同图）
{chart_md}

### 四种退出事先定义（价格以触发日收盘参考，实盘按次日开盘价重算）
- **价格止损（最后防线）**：盘中跌破买入价 −8%（上表已列收盘×0.92 参考）。
- **结构止损（主撤退）**：收盘 ≤ pivot（突破失败，锚点作废不复活）。
- **时间止损**：第 5 日收盘 ≤ 买入价 且 5 日 MFE < +3%；或第 10 日收盘 < +2% 且 10 日 MFE < +5%（宁宽勿紧）。
- **逻辑止损**：前 5 日内连续 2 日收盘 < 买入价 −2%，且从未摸 +3%。
- **无止盈封顶**，持有至 20 个交易日到期（右尾生意不封顶）。

### 历史统计参考（本地复跑，样本内迭代）
{chr(10).join(ref_lines)}
- 清单分（0–5，仅排序用，S 尾风外不救环境）：ret20≥15%、量比∈[0.95,2.0]、min_width≥2%、amt20≤1.15亿、ret60≤10% 各 1 分。
- 影子验收：前瞻一个完整非 C 波次且主观选中 ≥30 笔，按日等权期望>0 且实际成交期望>0 再议进 v3；中途不改参。
{MD_END}
"""

    # Append idempotently to report.md
    md_path = run_dir / "report.md"
    old_md = _strip_block(md_path.read_text(encoding="utf8"), MD_START, MD_END).rstrip()
    md_path.write_text(old_md + "\n\n" + md_section, encoding="utf8")

    # Append idempotently to report.html (base64 embed PNGs)
    html_path = run_dir / "report.html"
    frag = _md_to_html_fragment(md_section.replace(MD_START, "").replace(MD_END, "").strip(), run_dir, chart_files)
    html_block = f"{HTML_START}\n<hr style='margin:28px 0'>\n{frag}\n{HTML_END}"
    old_html = _strip_block(html_path.read_text(encoding="utf8"), HTML_START, HTML_END)
    if "</body>" in old_html:
        new_html = old_html.replace("</body>", html_block + "\n</body>", 1)
    else:
        new_html = old_html + "\n" + html_block
    html_path.write_text(new_html, encoding="utf8")

    result = dict(
        cut=cut_str,
        env=dict(code=env_code, label=env_label, breadth60=breadth60, mkt_ret20=mkt_ret20,
                 risk_budget_pct=risk_pct, low_breadth_div=low_div),
        counts=dict(new_today=len(new_today), in_window=len(in_window),
                    recent_15d=len(recent_trigs), near_watch=len(near_watch)),
        charts=chart_files,
        new_today=new_today,
        in_window=in_window,
        recent_15d=recent_trigs,
        near_watch=near_watch[:30],
        ref_stats=ref,
    )
    (run_dir / "psf_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf8"
    )
    print(
        f"[psf_v2] cut={cut_str} env={env_code} (b60={breadth60:.1%}, m20={mkt_ret20:+.1%}) "
        f"| new={len(new_today)} win={len(in_window)} recent15={len(recent_trigs)} near={len(near_watch)} "
        f"| charts={chart_files}",
        flush=True,
    )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Target local_runs/<dir> containing scan_result.json & market.csv")
    ap.add_argument("--bars", default=None, help="Optional temp dir with qfq <sym>.parquet files")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    run_for_dir(Path(args.run), bars_dir=args.bars, workers=args.workers)


if __name__ == "__main__":
    main()
