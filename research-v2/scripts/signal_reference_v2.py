#!/usr/bin/env python3
"""口径一增补：1) 信号后回撤深度(MAE)分布与路径特征；2) 相对强度(RS)分层。
信号与口径与 signal_reference.py 一致：参考价=信号日收盘(前复权)，未来窗口=信号日后1..H日，
只统计完整窗口。RS=combo_signals.csv 的 rs_dd60（信号日个股/等权指数相对强度距其60日高回撤，
只用信号日及之前数据）；R=combo_signals.csv 的 r（原回测移动止盈R口径）。
严禁未来函数：分层变量只用信号日信息，未来路径仅作统计对象。"""
import builtins, os, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

BASE = os.path.dirname(os.path.abspath(__file__))
H = [5, 10, 20, 40, 60]
FORMS = ["平台均衡", "VCP严格", "trough长底部"]
font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if os.path.exists(font):
    fm.fontManager.addfont(font); plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

class _Restricted(pickle.Unpickler):
    _ok = {"dict", "list", "tuple", "set", "str", "int", "float", "bool"}
    def find_class(self, module, name):
        if module == "builtins" and name in self._ok:
            return getattr(builtins, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")

_cache = {}
def load_stock(sym):
    if sym in _cache: return _cache[sym]
    path = os.path.join(BASE, "data", f"{sym}.pkl")
    if not os.path.exists(path): _cache[sym] = None; return None
    with open(path, "rb") as fh: raw = _Restricted(fh).load()
    kl = raw.get("kline") or []
    if not kl: _cache[sym] = None; return None
    df = pd.DataFrame(kl); df["date"] = pd.to_datetime(df["day"])
    for c in ["open", "high", "low", "close", "volume"]: df[c] = df[c].astype(float)
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    fac = sorted((pd.Timestamp(x["d"]), float(x["f"])) for x in raw.get("factor") or [])
    if fac:
        fd = np.array([x[0].value for x in fac]); fv = np.array([x[1] for x in fac])
        pos = np.searchsorted(fd, df["date"].values.astype("datetime64[ns]").astype(np.int64), side="right") - 1
        f = np.where(pos >= 0, fv[np.maximum(pos, 0)], fv[0])
        for c in ["open", "high", "low", "close"]: df[c] = df[c].values / f
    df = df[(df.close > 0) & (df.volume > 0)].reset_index(drop=True)
    _cache[sym] = df; return df

def load_signals():
    rows = []
    plat = pd.read_csv(os.path.join(BASE, "score_balanced.csv"), parse_dates=["date"])
    for s in plat.itertuples():
        rows.append(dict(form="平台均衡", sym=s.sym, date=s.date, width_file=s.width, stop_abs=np.nan))
    vcp = pd.read_csv(os.path.join(BASE, "vcp_trades.csv"), parse_dates=["date"])
    for s in vcp[vcp.group == "strict_fixed"].itertuples():
        rows.append(dict(form="VCP严格", sym=s.sym, date=s.date, width_file=s.width, stop_abs=np.nan))
    tr = pd.read_csv(os.path.join(BASE, "trough2_final_signals.csv"), parse_dates=["date"])
    for s in tr.itertuples():
        rows.append(dict(form="trough长底部", sym=s.sym, date=s.date, width_file=s.width, stop_abs=s.stop))
    sig = pd.DataFrame(rows)
    combo = pd.read_csv(os.path.join(BASE, "combo_signals.csv"), parse_dates=["date"])
    combo["form"] = combo.form.map({"平台": "平台均衡", "VCP": "VCP严格", "trough": "trough长底部"})
    sig = sig.merge(combo[["form", "sym", "date", "rs_dd60", "rs_ret60", "r"]],
                    on=["form", "sym", "date"], how="left", validate="one_to_one")
    assert sig.rs_dd60.notna().all() and sig.r.notna().all(), sig[sig.rs_dd60.isna()]
    return sig.sort_values(["form", "date", "sym"]).reset_index(drop=True)

def enrich(sig):
    out = []
    for s in sig.itertuples():
        df = load_stock(s.sym); rec = dict(form=s.form, sym=s.sym, date=s.date,
                                           rs_dd60=s.rs_dd60, rs_ret60=s.rs_ret60, r=s.r)
        if df is None: out.append(rec); continue
        pos = df.index[df.date == s.date]
        if len(pos) == 0: out.append(rec); continue
        t = int(pos[0]); ref = float(df.close[t])
        stop = ref * (1 - s.width_file) if s.form == "平台均衡" else \
               ref * 0.925 if s.form == "VCP严格" else float(s.stop_abs)
        rec.update(ref=ref, stop=stop, stop_width=1 - stop / ref, avail=len(df) - 1 - t)
        for h in H:
            if t + h < len(df):
                win = df.iloc[t + 1:t + h + 1]
                rec[f"mae{h}"] = float(win.low.min()) / ref - 1
                rec[f"mfe{h}"] = float(win.high.max()) / ref - 1
                rec[f"close{h}"] = float(df.close[t + h]) / ref - 1
                rec[f"stop_touch{h}"] = bool((win.low <= stop).any())
        if t + 60 < len(df):
            win = df.iloc[t + 1:t + 61]
            highs, lows = win.high.values, win.low.values
            rec["mae60_day"] = int(np.argmin(lows)) + 1
            rec["mfe60_day"] = int(np.argmax(highs)) + 1
            # 先摸+10%还是先摸止损（同日双触算先止损）
            outcome = "neither"
            for i in range(60):
                if lows[i] <= stop: outcome = "sl"; break
                if highs[i] >= ref * 1.10: outcome = "tp"; break
            rec["tp10_outcome"] = outcome
            # 摸到+10%之前先回撤多深
            tp_days = np.where(highs >= ref * 1.10)[0]
            if len(tp_days):
                d0 = int(tp_days[0])
                rec["mae_before_tp10"] = float(lows[:d0 + 1].min()) / ref - 1
                rec["tp10_day"] = d0 + 1
            # MAE20 出现之后，剩余窗口(21..60)还能否摸到+10%
            rec["touch10_after20"] = bool((highs[20:] >= ref * 1.10).any())
            rec["touch10_60"] = bool((highs >= ref * 1.10).any())
        out.append(rec)
    return pd.DataFrame(out)

def pct(x, d=1): return "—" if pd.isna(x) else f"{x*100:+.{d}f}%"
def prob(x): return "—" if pd.isna(x) else f"{x*100:.0f}%"

def main():
    det = enrich(load_signals())
    print(det.form.value_counts().to_dict(), "complete60", det.mae60.notna().sum())
    det.to_csv(os.path.join(BASE, "signal_reference_v2_detail.csv"), index=False)
    rows, L = [], []
    L.append("# 信号参考增补（口径一 v2）：回撤深度与相对强度分层\n")
    L.append("承接 `signal_reference.md`，口径不变：参考价=信号日收盘（前复权），未来窗口=信号日后 "
             "1..H 个交易日，只统计完整窗口，信号不去重。新增两块：信号后先要扛多深的回撤（MAE），"
             "以及按信号日相对强度（RS 距其 60 日高回撤，只用信号日及之前数据）分层看区分度。"
             "R 为原回测移动止盈口径（combo_signals.csv），与参考价口径的概率不是同一把尺子。\n")

    # ---------- 1) MAE 分布 ----------
    L.append("## 一、信号后回撤深度：进场后先要扛多深\n")
    for form in FORMS:
        g = det[det.form == form]
        L.append(f"### {form}（{len(g)} 笔，止损宽中位 {pct(-g.stop_width.median())}）\n")
        L.append("| 窗口 | n | MAE中位 | MAE四分位(p25~p75) | 最差10%线(p10) | MAE中位折合止损宽 | 跌破失效位概率 |")
        L.append("|---|---|---|---|---|---|---|")
        for h in H:
            s = g[f"mae{h}"].dropna()
            rows.append(dict(section="mae", form=form, horizon=h, n=len(s),
                             mae_median=s.median(), mae_p25=s.quantile(.25), mae_p75=s.quantile(.75),
                             mae_p10=s.quantile(.10),
                             mae_median_in_stopwidth=(s / g.loc[s.index, "stop_width"]).median(),
                             stop_touch_prob=g[f"stop_touch{h}"].mean()))
            L.append(f"| {h}日 | {len(s)} | {pct(s.median())} | {pct(s.quantile(.25))} ~ {pct(s.quantile(.75))} "
                     f"| {pct(s.quantile(.10))} | {(s / g.loc[s.index,'stop_width']).median():.2f}倍 "
                     f"| {prob(g[f'stop_touch{h}'].mean())} |")
        L.append("")
    # 路径特征
    L.append("### 路径特征：先回撤多深、再涨的概率还剩多少\n")
    L.append("| 形态 | 60日最低点中位时点 | 60日最高点中位时点 | 摸到+10%者摸到前先回撤中位 | "
             "20日内回撤≤-5%后21~60日再摸+10% | 20日内跌破失效位后21~60日再摸+10% | 20日内未跌破失效位者60日内摸+10% |")
    L.append("|---|---|---|---|---|---|---|")
    for form in FORMS:
        g = det[(det.form == form) & det.mae60.notna()]
        deep = g[g.mae20 <= -0.05]; broke = g[g.stop_touch20 == True]; held = g[g.stop_touch20 == False]
        rows.append(dict(section="path", form=form, n=len(g), mae60_day_median=g.mae60_day.median(),
                         mfe60_day_median=g.mfe60_day.median(),
                         mae_before_tp10_median=g.mae_before_tp10.median(),
                         n_mae20_le_5=len(deep), touch10_after20_given_deep=deep.touch10_after20.mean() if len(deep) else np.nan,
                         n_broke20=len(broke), touch10_after20_given_broke=broke.touch10_after20.mean() if len(broke) else np.nan,
                         n_held20=len(held), touch10_60_given_held=held.touch10_60.mean() if len(held) else np.nan))
        L.append(f"| {form} | 第{g.mae60_day.median():.0f}日 | 第{g.mfe60_day.median():.0f}日 "
                 f"| {pct(g.mae_before_tp10.median())}（n={g.mae_before_tp10.notna().sum()}） "
                 f"| {prob(deep.touch10_after20.mean())}（n={len(deep)}） "
                 f"| {prob(broke.touch10_after20.mean())}（n={len(broke)}） "
                 f"| {prob(held.touch10_60.mean())}（n={len(held)}） |")
    L.append("")
    # 按 MAE20 深度分桶
    L.append("按前 20 日回撤深度分桶，看后面还剩多少机会（60 日口径）：\n")
    buckets = [("回撤>-3%", lambda x: x > -0.03), ("-3%~-6%", lambda x: (x <= -0.03) & (x > -0.06)),
               ("-6%~-10%", lambda x: (x <= -0.06) & (x > -0.10)), ("≤-10%", lambda x: x <= -0.10)]
    L.append("| 形态 | 前20日回撤 | n | 60日内摸+10% | 21~60日再摸+10% | 60日收盘中位 | R均值 |")
    L.append("|---|---|---|---|---|---|---|")
    for form in FORMS:
        g = det[(det.form == form) & det.mae60.notna()]
        for name, fn in buckets:
            b = g[fn(g.mae20)]
            if not len(b): continue
            rows.append(dict(section="mae20_bucket", form=form, bucket=name, n=len(b),
                             touch10_60=b.touch10_60.mean(), touch10_after20=b.touch10_after20.mean(),
                             close60_median=b.close60.median(), r_mean=b.r.mean()))
            L.append(f"| {form} | {name} | {len(b)} | {prob(b.touch10_60.mean())} "
                     f"| {prob(b.touch10_after20.mean())} | {pct(b.close60.median())} | {b.r.mean():+.2f} |")
    L.append("")

    # ---------- 2) RS 分层 ----------
    L.append("## 二、相对强度分层：信号日 RS 越强，后面越好吗\n")
    L.append("RS = 个股价/全市场等权指数，取信号日 RS 距其此前 60 日最高的回撤（rs_dd60）。"
             "注意 trough 定义里已含 RS 距高 >−15%，所以 trough 没有 <−15% 档，这是定义截断、不是数据缺失。\n")
    tiers = [(">-5%（最强）", lambda x: x > -0.05), ("-5%~-10%", lambda x: (x <= -0.05) & (x > -0.10)),
             ("-10%~-15%", lambda x: (x <= -0.10) & (x > -0.15)), ("≤-15%（最弱）", lambda x: x <= -0.15)]
    L.append("| 形态 | RS档 | n | 占比 | MFE20中位 | 20日摸+10% | 60日内先摸+10% | 先摸止损 | MAE20中位 | R均值 | R均值(2017后) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for form in FORMS:
        g = det[det.form == form]
        for name, fn in tiers:
            b = g[fn(g.rs_dd60)]; bc = b[b.mae60.notna()]
            if not len(b):
                L.append(f"| {form} | {name} | 0 | 0% | — | — | — | — | — | — | — |"); continue
            r17 = b[b.date >= "2017-01-01"].r
            rows.append(dict(section="rs_tier", form=form, tier=name, n=len(b), share=len(b)/len(g),
                             mfe20_median=b.mfe20.median(), touch10_20=(b.mfe20 >= .10).mean(),
                             tp10_first=(bc.tp10_outcome == "tp").mean() if len(bc) else np.nan,
                             sl_first=(bc.tp10_outcome == "sl").mean() if len(bc) else np.nan,
                             mae20_median=b.mae20.median(), r_mean=b.r.mean(),
                             r_mean_2017=r17.mean() if len(r17) else np.nan, n_2017=len(r17)))
            L.append(f"| {form} | {name} | {len(b)} | {len(b)/len(g)*100:.0f}% | {pct(b.mfe20.median())} "
                     f"| {prob((b.mfe20 >= .10).mean())} | {prob((bc.tp10_outcome=='tp').mean())} "
                     f"| {prob((bc.tp10_outcome=='sl').mean())} | {pct(b.mae20.median())} "
                     f"| {b.r.mean():+.2f} | {r17.mean():+.2f}（n={len(r17)}） |" if len(r17) else
                     f"| {form} | {name} | {len(b)} | {len(b)/len(g)*100:.0f}% | {pct(b.mfe20.median())} "
                     f"| {prob((b.mfe20 >= .10).mean())} | {prob((bc.tp10_outcome=='tp').mean())} "
                     f"| {prob((bc.tp10_outcome=='sl').mean())} | {pct(b.mae20.median())} | {b.r.mean():+.2f} | — |")
    L.append("")
    L.append("![MAE分布](signal_reference_v2_mae.png)\n")
    L.append("![RS分层](signal_reference_v2_rs.png)\n")
    L.append("## 怎么读（结论）\n")
    L.append("- **平台均衡的回撤最难扛**：20 日 MAE 中位 -6.3%，是止损宽的 1.57 倍，63% 会跌破失效位；"
             "但跌破后 21~60 日仍有 40% 再摸 +10%，20 日内守住失效位的 94% 摸到 +10%。窄止损的代价是大量被洗，"
             "主观上要么接受止损后看是否收回再入，要么一开始就按更宽的心理回撤定仓。")
    L.append("- **VCP 回撤居中**：20 日 MAE 中位 -5.4%（0.72 倍止损宽），28% 跌破 -7.5% 失效位；"
             "跌破后只剩 29% 再摸 +10%，失效位对 VCP 更有区分力，破了更该认。")
    L.append("- **trough 回撤最浅**（相对其宽止损）：20 日 MAE 中位 -3.6%，仅 0.26 倍止损宽，9% 跌破失效位，"
             "最低点中位在第 10 日、最高点在第 33 日，先蹲后跳；前 20 日回撤 ≤-10% 的一档明显变差（R -0.59），"
             "是 trough 内部的危险信号。")
    L.append("- **前 20 日回撤深度本身是强区分变量**（事后路径变量，不能当入场过滤，但能当持有期管理）："
             "三套都是回撤 >-3% 一档 R 最高（平台 +4.42、VCP +1.91、trough +1.08），≤-10% 一档全为负。"
             "进场后 20 日还没站稳、回撤过深的，后面期望已转负。")
    L.append("- **RS 分层区分度弱、非单调**：平台最强档（>-5%）R 反而最低（+0.48，2017 后 -0.04），"
             "-5%~-10% 档最高（+1.33）；VCP 最弱档摸 +10% 概率最高（54%）；trough 三档接近（R +0.65~+0.78）。"
             "与组合报告结论一致：RS 只在 trough 定义内部（>-15% 截断）起作用，信号出现后再按 RS 强弱挑票没有增量，"
             "不要用 RS 给三套名单排序或否决。")
    L.append("- 样本量提醒：RS 分档后单档 n=28~383，平台/VCP 各档差异多在噪音范围；"
             "所有定义样本内迭代，概率按近年打折看。\n")
    pd.DataFrame(rows).to_csv(os.path.join(BASE, "signal_reference_v2_stats.csv"), index=False)
    with open(os.path.join(BASE, "signal_reference_v2.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    # ---------- 图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, form in zip(axes, FORMS):
        g = det[det.form == form]
        data = [g[f"mae{h}"].dropna().values * 100 for h in H]
        ax.boxplot(data, labels=[f"{h}日" for h in H], showfliers=False)
        ax.axhline(-g.stop_width.median() * 100, color="red", ls="--", lw=1,
                   label=f"止损宽中位 {pct(-g.stop_width.median())}")
        ax.set_title(form); ax.grid(alpha=.2); ax.legend(fontsize=8)
    axes[0].set_ylabel("MAE（%）")
    fig.suptitle("信号后最大回撤（MAE）分布：箱体=四分位，须=p10~p90外截断显示")
    fig.tight_layout(); fig.savefig(os.path.join(BASE, "signal_reference_v2_mae.png"), dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    tier_names = [t[0] for t in tiers]
    for ax, form in zip(axes, FORMS):
        g = det[det.form == form]; x = np.arange(len(tiers))
        touch, rmean, ns = [], [], []
        for _, fn in tiers:
            b = g[fn(g.rs_dd60)]; ns.append(len(b))
            touch.append((b.mfe20 >= .10).mean() * 100 if len(b) else np.nan)
            rmean.append(b.r.mean() if len(b) else np.nan)
        ax.bar(x - .2, touch, .4, label="20日摸+10%概率(%)")
        ax2 = ax.twinx(); ax2.bar(x + .2, rmean, .4, color="darkorange", label="R均值")
        ax2.axhline(0, color="gray", lw=.8)
        for i, n in enumerate(ns): ax.text(i, max(touch[i] if not np.isnan(touch[i]) else 0, 0) + 1, f"n={n}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(tier_names, rotation=20, fontsize=8)
        ax.set_title(form); ax.grid(alpha=.2)
    fig.suptitle("相对强度（RS距60日高）分层：摸+10%概率与R均值")
    fig.tight_layout(); fig.savefig(os.path.join(BASE, "signal_reference_v2_rs.png"), dpi=130); plt.close(fig)
    print("done")

if __name__ == "__main__":
    main()
