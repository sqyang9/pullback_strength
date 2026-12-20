#!/usr/bin/env python3
"""口径一：三套信号的「参考统计」（给主观交易者看进出场参考，不是账户收益）。

信号（不重定义形态、不去重、信号重叠照单全收）：
  平台均衡档  score_balanced.csv            date=确认日，止损=确认日收盘*(1-width)（平台顶）
  VCP严格档   vcp_trades.csv group=strict_fixed，date=信号日，止损=信号日收盘*0.925（-7.5%）
  trough      trough2_final_signals.csv     date=信号日，止损=文件 stop（绝对价，前复权口径）

口径：
  参考价 = 信号日收盘（前复权，新浪未复权价/factor，与既有脚本相同口径）；
  另给次日开盘为参考价的对照列（同一段未来路径，只换分母）。
  未来窗口 = 信号日之后第 1..H 个该股交易日（H=5/10/20/40/60）。
  只统计有完整 H 日窗口的信号，截断笔数单独报 n（不拿半截窗口凑数）。
  MFE_H = 窗口内最高价/参考价-1；MAE_H = 窗口内最低价/参考价-1（负数）；
  收盘收益_H = 第 H 日收盘/参考价-1。摸到 +x% = MFE_H >= x。
  先止盈/先止损：60 日内逐日看，止盈位=参考价*(1+x)（x=5/10/15/20%），
  止损位如上；同一天高低价双触按「先止损」保守计，并单独报双触笔数。
  市场状态用信号日前一交易日的 trough2_market.csv：
    mkt_dd250 < -0.20 -> 熊末深跌；
    mkt_above60 且 mkt_dd250 > -0.10 且 breadth60 > 0.5 -> 强势；否则震荡；
    dd250 缺失 -> 未知。
  信号/状态判定只用当时数据；统计未来收益本身是本报告的目的。
  不含费用、滑点、涨跌停不可成交、仓位与组合截断 —— 不是账户收益。

最近清单的价格尝试用新浪公开接口增量更新到最新交易日（只更新价格，
不重扫信号；live 形成中名单仍为文件截止日口径），拉不到就用本地日线截止日。
结果缓存 signal_reference_live_cache.json，删掉可强制重拉。

产出：signal_reference.md / signal_reference_stats.csv /
      signal_reference_cases_platform.png / _vcp.png / _trough.png
未运行原仓库 sqyang9 任何代码。
"""
import builtins
import json
import os
import pickle
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
HORIZONS = [5, 10, 20, 40, 60]
TP_LEVELS = [0.05, 0.10, 0.15, 0.20]
FORMS = ["平台均衡", "VCP严格", "trough长底部"]
FORM_FILE = {"平台均衡": "platform", "VCP严格": "vcp", "trough长底部": "trough"}


# ---------- 日线加载（前复权：未复权价 / 当时 factor；受限 unpickler 只读纯数据） ----------
class _Restricted(pickle.Unpickler):
    _ok = {"dict", "list", "tuple", "set", "str", "int", "float", "bool"}

    def find_class(self, module, name):
        if module == "builtins" and name in self._ok:
            return getattr(builtins, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


_cache = {}


def load_stock(sym):
    if sym in _cache:
        return _cache[sym]
    path = os.path.join(BASE, "data", f"{sym}.pkl")
    if not os.path.exists(path):
        _cache[sym] = None
        return None
    with open(path, "rb") as fh:
        raw = _Restricted(fh).load()
    kl = raw.get("kline") or []
    if not kl:
        _cache[sym] = None
        return None
    df = pd.DataFrame(kl)
    df["date"] = pd.to_datetime(df["day"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    fac = sorted((pd.Timestamp(x["d"]), float(x["f"])) for x in raw.get("factor") or [])
    if fac:
        fd = np.array([x[0].value for x in fac])
        fv = np.array([x[1] for x in fac])
        pos = np.searchsorted(
            fd, df["date"].values.astype("datetime64[ns]").astype(np.int64), side="right"
        ) - 1
        f = np.where(pos >= 0, fv[np.maximum(pos, 0)], fv[0])
        for c in ["open", "high", "low", "close"]:
            df[c] = df[c].values / f
    df = df[(df.close > 0) & (df.volume > 0)].reset_index(drop=True)
    _cache[sym] = df
    return df


def stock_names():
    path = os.path.join(BASE, "data", "_list.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return {r["symbol"]: r["name"] for r in json.load(fh)}


# ---------- 市场状态（信号日前一交易日） ----------
def market_states():
    mkt = pd.read_csv(os.path.join(BASE, "trough2_market.csv"), parse_dates=["date"])
    mkt = mkt.sort_values("date").reset_index(drop=True)

    def label(row):
        if pd.isna(row.mkt_dd250):
            return "未知"
        if row.mkt_dd250 < -0.20:
            return "熊末深跌"
        above = row.mkt_above60
        if isinstance(above, str):
            above = above.strip().lower() == "true"
        if bool(above) and row.mkt_dd250 > -0.10 and row.breadth60 > 0.5:
            return "强势"
        return "震荡"

    mkt["state"] = [label(r) for r in mkt.itertuples()]
    return mkt


def state_before(mkt, dates, signal_date):
    """信号日前一个市场交易日的状态（严格早于信号日）。"""
    i = np.searchsorted(dates, np.datetime64(signal_date), side="left") - 1
    if i < 0:
        return "未知"
    return mkt.state.iloc[i]


# ---------- 信号清单 ----------
def load_signals():
    rows = []
    plat = pd.read_csv(os.path.join(BASE, "score_balanced.csv"), parse_dates=["date"])
    for s in plat.itertuples():
        rows.append(dict(form="平台均衡", sym=s.sym, date=s.date, width_file=s.width,
                         stop_abs=np.nan))
    vcp = pd.read_csv(os.path.join(BASE, "vcp_trades.csv"), parse_dates=["date"])
    vcp = vcp[vcp.group == "strict_fixed"]
    for s in vcp.itertuples():
        rows.append(dict(form="VCP严格", sym=s.sym, date=s.date, width_file=s.width,
                         stop_abs=np.nan))
    tr = pd.read_csv(os.path.join(BASE, "trough2_final_signals.csv"),
                     parse_dates=["date", "buy_date"])
    for s in tr.itertuples():
        rows.append(dict(form="trough长底部", sym=s.sym, date=s.date,
                         width_file=s.width, stop_abs=s.stop))
    sig = pd.DataFrame(rows).sort_values(["form", "date", "sym"]).reset_index(drop=True)
    return sig


# ---------- 单笔信号的未来路径统计 ----------
def enrich(sig, mkt):
    mkt_dates = mkt.date.values.astype("datetime64[ns]")
    out = []
    for s in sig.itertuples():
        df = load_stock(s.sym)
        rec = dict(form=s.form, sym=s.sym, date=s.date, width_file=s.width_file,
                   state=state_before(mkt, mkt_dates, s.date),
                   found=False, ref=np.nan, stop=np.nan, stop_width=np.nan,
                   next_open=np.nan, gap_next_open=np.nan, avail_days=0,
                   last_date=pd.NaT, last_close=np.nan, chg_since=np.nan,
                   mfe_since=np.nan, mae_since=np.nan)
        if df is None:
            out.append(rec)
            continue
        pos = df.index[df.date == s.date]
        if len(pos) == 0:
            out.append(rec)
            continue
        t = int(pos[0])
        ref = float(df.close[t])
        if s.form == "平台均衡":
            stop = ref * (1 - s.width_file)
        elif s.form == "VCP严格":
            stop = ref * 0.925
        else:
            stop = float(s.stop_abs)
        rec.update(found=True, t_idx=t, ref=ref, stop=stop,
                   stop_width=1 - stop / ref, avail_days=len(df) - 1 - t,
                   last_date=df.date.iloc[-1], last_close=float(df.close.iloc[-1]))
        if t + 1 < len(df):
            rec["next_open"] = float(df.open[t + 1])
            rec["gap_next_open"] = rec["next_open"] / ref - 1
        fut = df.iloc[t + 1:]
        if len(fut):
            rec["chg_since"] = float(df.close.iloc[-1]) / ref - 1
            rec["mfe_since"] = float(fut.high.max()) / ref - 1
            rec["mae_since"] = float(fut.low.min()) / ref - 1
        for h in HORIZONS:
            if t + h < len(df):
                win = df.iloc[t + 1: t + h + 1]
                rec[f"mfe{h}"] = float(win.high.max()) / ref - 1
                rec[f"mae{h}"] = float(win.low.min()) / ref - 1
                rec[f"close{h}"] = float(df.close[t + h]) / ref - 1
                rec[f"stop_touch{h}"] = bool((win.low <= stop).any())
                if rec["next_open"] == rec["next_open"]:
                    rec[f"mfe{h}_no"] = float(win.high.max()) / rec["next_open"] - 1
                    rec[f"close{h}_no"] = float(df.close[t + h]) / rec["next_open"] - 1
            else:
                rec[f"mfe{h}"] = rec[f"mae{h}"] = rec[f"close{h}"] = np.nan
                rec[f"stop_touch{h}"] = np.nan
                rec[f"mfe{h}_no"] = rec[f"close{h}_no"] = np.nan
        # 60 日内先止盈还是先止损（同日双触算先止损）
        rec["complete60"] = t + 60 < len(df)
        if rec["complete60"]:
            win = df.iloc[t + 1: t + 61]
            highs, lows = win.high.values, win.low.values
            rec["mfe60_day"] = int(np.argmax(highs)) + 1
            for tp in TP_LEVELS:
                key = f"tp{int(tp * 100)}"
                tp_price = ref * (1 + tp)
                outcome, day, both = "neither", np.nan, False
                for i in range(60):
                    hit_tp = highs[i] >= tp_price
                    hit_sl = lows[i] <= stop
                    if hit_tp and hit_sl:
                        outcome, day, both = "sl", i + 1, True
                        break
                    if hit_sl:
                        outcome, day = "sl", i + 1
                        break
                    if hit_tp:
                        outcome, day = "tp", i + 1
                        break
                rec[f"{key}_outcome"] = outcome
                rec[f"{key}_day"] = day
                rec[f"{key}_both"] = both
        out.append(rec)
    return pd.DataFrame(out)


# ---------- 聚合 ----------
def q(series, p):
    s = series.dropna()
    return float(s.quantile(p)) if len(s) else np.nan


def horizon_rows(det):
    rows = []
    for form in FORMS:
        g = det[det.form == form]
        for h in HORIZONS:
            sub = g.dropna(subset=[f"mfe{h}"])
            mfe, mae, clo = sub[f"mfe{h}"], sub[f"mae{h}"], sub[f"close{h}"]
            rows.append(dict(
                section="horizon", form=form, state="全部", horizon_days=h,
                n_total=len(g), n_complete=len(sub), n_truncated=len(g) - len(sub),
                mfe_mean=mfe.mean(), mfe_p25=q(mfe, .25), mfe_median=mfe.median(),
                mfe_p75=q(mfe, .75), mfe_p90=q(mfe, .90),
                close_mean=clo.mean(), close_p25=q(clo, .25), close_median=clo.median(),
                close_p75=q(clo, .75), close_pos_prob=(clo > 0).mean() if len(clo) else np.nan,
                touch5_prob=(mfe >= .05).mean() if len(mfe) else np.nan,
                touch10_prob=(mfe >= .10).mean() if len(mfe) else np.nan,
                touch20_prob=(mfe >= .20).mean() if len(mfe) else np.nan,
                mae_mean=mae.mean(), mae_p10=q(mae, .10), mae_p25=q(mae, .25),
                mae_median=mae.median(),
                stop_touch_prob=sub[f"stop_touch{h}"].astype(float).mean() if len(sub) else np.nan,
                capture_agg=(clo.mean() / mfe.mean()) if len(sub) and mfe.mean() else np.nan,
                close_mean_nextopen=sub[f"close{h}_no"].mean(),
                close_median_nextopen=sub[f"close{h}_no"].median(),
                mfe_median_nextopen=sub[f"mfe{h}_no"].median(),
                stop_width_median=g.stop_width.median(),
            ))
    return rows


def first_touch_rows(det):
    rows = []
    for form in FORMS:
        g = det[(det.form == form) & det.complete60]
        total = len(det[det.form == form])
        for tp in TP_LEVELS:
            key = f"tp{int(tp * 100)}"
            oc = g[f"{key}_outcome"]
            rows.append(dict(
                section="first_touch_60d", form=form, state="全部", horizon_days=60,
                tp_pct=tp, n_total=total, n_complete=len(g), n_truncated=total - len(g),
                tp_first_prob=(oc == "tp").mean() if len(g) else np.nan,
                sl_first_prob=(oc == "sl").mean() if len(g) else np.nan,
                neither_prob=(oc == "neither").mean() if len(g) else np.nan,
                same_day_both_n=int(g[f"{key}_both"].sum()) if len(g) else 0,
                same_day_both_prob=g[f"{key}_both"].mean() if len(g) else np.nan,
                median_days_tp_first=g.loc[oc == "tp", f"{key}_day"].median(),
                median_days_sl_first=g.loc[oc == "sl", f"{key}_day"].median(),
                stop_width_median=g.stop_width.median(),
            ))
    return rows


def state_rows(det):
    rows = []
    for form in FORMS:
        for state in ["强势", "震荡", "熊末深跌", "未知"]:
            g = det[(det.form == form) & (det.state == state)]
            if not len(g):
                rows.append(dict(section="state", form=form, state=state, n_total=0,
                                 n_complete20=0, n_complete60=0))
                continue
            g20 = g.dropna(subset=["mfe20"])
            g60 = g[g.complete60]
            rows.append(dict(
                section="state", form=form, state=state, n_total=len(g),
                n_complete20=len(g20), n_complete60=len(g60),
                mfe20_median=g20.mfe20.median(),
                touch10_20d_prob=(g20.mfe20 >= .10).mean() if len(g20) else np.nan,
                touch10_60d_prob=(g60.mfe60 >= .10).mean() if len(g60) else np.nan,
                close20_median=g20.close20.median(),
                close20_mean=g20.close20.mean(),
                close20_pos_prob=(g20.close20 > 0).mean() if len(g20) else np.nan,
                tp10_first_prob=(g60.tp10_outcome == "tp").mean() if len(g60) else np.nan,
                sl_first_prob_tp10=(g60.tp10_outcome == "sl").mean() if len(g60) else np.nan,
                stop_width_median=g.stop_width.median(),
            ))
    return rows


# ---------- 新浪增量（只更新最近清单价格） ----------
def sina_latest(symbols):
    """返回 {sym: {date, close_qfq}}；失败返回 {}。带本地缓存。"""
    cache_path = os.path.join(BASE, "signal_reference_live_cache.json")
    cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, encoding="utf-8") as fh:
                cache = json.load(fh)
        except Exception:
            cache = {}
    todo = [s for s in symbols if s not in cache]
    hdr = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}

    def fetch(sym):
        def get(url):
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.read().decode("utf-8", "ignore")

        kl = json.loads(get(
            "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
            f"CN_MarketData.getKLineData?symbol={sym}&scale=240&ma=no&datalen=10"))
        if not kl:
            return sym, None
        last = kl[-1]
        txt = get(f"https://finance.sina.com.cn/realstock/company/{sym}/qfq.js")
        m = re.search(r"\{.*\}", txt, re.S)
        fac = json.loads(m.group(0))["data"] if m else []
        day = pd.Timestamp(last["day"])
        applicable = [float(x["f"]) for x in fac if pd.Timestamp(x["d"]) <= day]
        # factor 列表按日期降序：取不晚于当日且日期最近的一个
        dated = sorted(((pd.Timestamp(x["d"]), float(x["f"])) for x in fac
                        if pd.Timestamp(x["d"]) <= day), reverse=True)
        f = dated[0][1] if dated else (float(fac[-1]["f"]) if fac else 1.0)
        _ = applicable
        return sym, dict(date=last["day"], close_qfq=float(last["close"]) / f,
                         raw_close=float(last["close"]))

    if todo:
        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                for sym, val in pool.map(fetch, todo):
                    if val:
                        cache[sym] = val
            with open(cache_path, "w", encoding="utf-8") as fh:
                json.dump(cache, fh, ensure_ascii=False, indent=1)
        except Exception as exc:  # 拉不到就用本地截止日，不硬凑
            print(f"新浪增量失败（{exc}），最近清单用本地日线截止日")
    return {s: cache[s] for s in symbols if s in cache}


# ---------- 案例图 ----------
def case_plots(det, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm

    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if os.path.exists(font):
        fm.fontManager.addfont(font)
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["axes.unicode_minus"] = False

    paths = {}
    for form in FORMS:
        g = det[det.form == form].reset_index(drop=True)
        rng = np.random.default_rng(42)  # 每套独立种子42，不挑图
        idx = rng.choice(len(g), size=6, replace=False)
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        for ax, i in zip(axes.ravel(), idx):
            s = g.iloc[i]
            df = load_stock(s.sym)
            t = int(s.t_idx)
            lo, hi = max(0, t - 60), min(len(df), t + 61)
            win = df.iloc[lo:hi].reset_index(drop=True)
            x = np.arange(lo, hi) - t  # 信号日=0
            for xi, r in zip(x, win.itertuples()):
                color = "#c0392b" if r.close >= r.open else "#1e8449"
                ax.plot([xi, xi], [r.low, r.high], color=color, lw=0.7)
                ax.plot([xi, xi], [r.open, r.close], color=color, lw=2.4)
            ax.axvline(0, color="#2471a3", lw=1.0, ls="--")
            ax.scatter([0], [s.ref], s=70, marker="^", color="#2471a3", zorder=5,
                       label="信号日收盘")
            ax.axhline(s.stop, color="#c0392b", lw=1.1, ls=":", label="止损位")
            fut = df.iloc[t + 1: t + 61]
            if len(fut):
                j = int(fut.high.values.argmax())
                ax.scatter([j + 1], [fut.high.iloc[j]], s=80, marker="*",
                           color="#b7950b", zorder=5, label="后60日最高")
            ax.set_title(
                f"{s.sym} {names.get(s.sym, '')} {s.date:%Y-%m-%d} {s.state}\n"
                f"MFE60 {s.mfe60:+.1%} MAE60 {s.mae60:+.1%} 收盘60 {s.close60:+.1%} "
                f"止损宽 {s.stop_width:.1%}", fontsize=10)
            ax.set_xlabel("相对信号日（交易日）", fontsize=9)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, loc="best")
        fig.suptitle(f"{form} 随机6笔（种子42，信号日前60日至后60日，前复权）", fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        path = os.path.join(BASE, f"signal_reference_cases_{FORM_FILE[form]}.png")
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths[form] = path
        print(form, "案例", [f"{g.iloc[i].sym}@{g.iloc[i].date:%Y-%m-%d}" for i in idx])
    return paths


# ---------- 格式化 ----------
def pct(x, digits=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.{digits}f}%"


def prob(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.0f}%"


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    names = stock_names()
    mkt = market_states()
    sig = load_signals()
    det = enrich(sig, mkt)
    missing = det[~det.found]
    print("信号", len(det), det.form.value_counts().to_dict(),
          "日线缺失", len(missing))
    print("状态分布\n", pd.crosstab(det.form, det.state).to_string())
    print("完整60", det.groupby("form").complete60.agg(["sum", "count"]).to_string())
    data_end = det.last_date.max()

    stats = pd.DataFrame(horizon_rows(det) + first_touch_rows(det) + state_rows(det))

    # ---- 最近信号（2026年以来）+ live 价格增量 ----
    recent = det[det.date >= "2026-01-01"].copy().sort_values(["form", "date", "sym"])
    live_sig = pd.read_csv(os.path.join(BASE, "live_signals_recent.csv"),
                           parse_dates=["t0_date", "confirm_date", "last_date"])
    live_form = pd.read_csv(os.path.join(BASE, "live_forming_recent.csv"),
                            parse_dates=["t0_date", "last_date"])
    symbols = sorted(set(recent.sym) | set(live_sig.sym))
    latest = sina_latest(symbols)
    latest_dates = [v["date"] for v in latest.values()]
    price_asof = max(latest_dates) if latest_dates else f"{data_end:%Y-%m-%d}"
    print(f"新浪增量 {len(latest)}/{len(symbols)} 只，最新价日期 {price_asof}")

    def updated(sym, fallback_close, fallback_date):
        v = latest.get(sym)
        if v and pd.Timestamp(v["date"]) > pd.Timestamp(fallback_date):
            return v["close_qfq"], pd.Timestamp(v["date"]), True
        return fallback_close, pd.Timestamp(fallback_date), False

    recent_rows = []
    for s in recent.itertuples():
        close_now, date_now, is_new = updated(s.sym, s.last_close, s.last_date)
        recent_rows.append(dict(
            section="recent_2026", form=s.form, sym=s.sym, name=names.get(s.sym, ""),
            date=f"{s.date:%Y-%m-%d}", state=s.state, ref_close=s.ref, stop=s.stop,
            stop_width=s.stop_width, price_asof=f"{date_now:%Y-%m-%d}",
            close_now=close_now, chg_since=close_now / s.ref - 1,
            mfe_since=s.mfe_since, mae_since=s.mae_since,
            trading_days_since=int(s.avail_days) + (1 if is_new else 0),
            below_stop=bool(close_now <= s.stop)))
    recent_df = pd.DataFrame(recent_rows)
    stats_out = pd.concat([stats, recent_df], ignore_index=True, sort=False)
    stats_path = os.path.join(BASE, "signal_reference_stats.csv")
    stats_out.to_csv(stats_path, index=False)

    case_paths = case_plots(det, names)

    # ---- 报告 ----
    hz = stats[stats.section == "horizon"].set_index(["form", "horizon_days"])
    ft = stats[stats.section == "first_touch_60d"].set_index(["form", "tp_pct"])
    st = stats[stats.section == "state"].set_index(["form", "state"])

    def h(form, days, col):
        return hz.loc[(form, days), col]

    overlap_same_day = (det.groupby(["sym", "date"]).form.nunique() > 1).sum()
    mkt_last = mkt.iloc[-1]

    L = []
    L.append("# 信号参考统计：三套形态信号之后，价格通常怎么走")
    L.append("")
    L.append(f"生成日期口径：本地日线到 {data_end:%Y-%m-%d}；最近清单价格"
             f"{'已用新浪增量更新到 ' + price_asof if latest else '未能拉到新浪增量，用本地截止日'}。"
             "脚本 `signal_reference.py` 可复跑。")
    L.append("")
    L.append("## 先说清这是什么、不是什么")
    L.append("")
    L.append("- 这是**信号参考统计**：每出现一次信号，就看它之后 5/10/20/40/60 个交易日价格走成什么样，"
             "给主观交易者定入场参考、失效位、止盈预期和持有期。**它不是账户收益**：没算仓位、没算同时持有几只、"
             "没算费用滑点、没算涨跌停买不进卖不出。")
    L.append("- **信号不去重**：同一只股票反复出信号算多次，三套之间同一天撞上也各算各的"
             f"（同股同日跨形态撞车 {overlap_same_day} 次）。所以笔数是「信号次数」，不是「交易次数」，"
             "扎堆时期的信号权重会被放大。")
    L.append("- 参考价 = **信号日收盘**（前复权）。表里另有一列「次日开盘口径」对照：同一段未来路径，"
             "只把参考价换成次日开盘——真下单多半是这个价，两列差多少就是隔夜跳空吃掉/送出的部分。")
    L.append("- 只统计有**完整窗口**的信号：比如算 60 日指标，信号后不足 60 个交易日的不进分母，"
             "截断笔数在表里报了 n。MFE = 窗口内最高价相对参考价的涨幅（摸到过的最好价），"
             "MAE = 窗口内最低价相对参考价的跌幅（最难受的时刻），都不是能保证成交到的价。")
    L.append("- 先止盈/先止损在 60 日内逐日判定；同一天高低价把两边都摸了，按**先止损**保守计，"
             "双触笔数单独列出。止损位：平台 = 平台顶（确认日收盘×(1−width)），VCP = 信号日收盘 −7.5%，"
             "trough = 文件里的 stop（确认前 20 日低点一带）。注意 VCP/trough 原回测是次日开盘买入、"
             "止损按买入价算，这里统一锚到信号日收盘，数字和原 R 口径不会完全对上，这是故意的参考口径。")
    L.append("- 市场状态用**信号日前一交易日**判定：等权指数距 250 日高点回撤 <−20% 为「熊末深跌」；"
             "站上 MA60、回撤 >−10%、站上 MA60 的股票占比 >50% 为「强势」；其余「震荡」；数据不够为「未知」。"
             f"本地市场数据到 {mkt_last.date:%Y-%m-%d}，当天状态是「{mkt_last.state}」"
             f"（dd250 {mkt_last.mkt_dd250:.1%}，breadth60 {mkt_last.breadth60:.0%}）。")
    L.append("- 三套形态的定义都是样本内迭代出来的（2009–2026 全样本），下面的概率是历史频率、不是承诺；"
             "年代衰减在之前的报告里已经确认过，近年口径要打折看。")
    L.append("")

    # 总览
    L.append("## 总览：一眼看三套的脾气")
    L.append("")
    rows = []
    for form in FORMS:
        g = det[det.form == form]
        rows.append([
            form, len(g), f"{g.date.min():%Y-%m-%d}~{g.date.max():%Y-%m-%d}",
            f"{g.stop_width.median():.1%}", pct(g.gap_next_open.median(), 2),
            pct(h(form, 20, "mfe_median")), prob(h(form, 20, "touch10_prob")),
            pct(h(form, 20, "close_median")), pct(h(form, 60, "mfe_median")),
            prob(ft.loc[(form, 0.10), "tp_first_prob"]),
            prob(ft.loc[(form, 0.10), "sl_first_prob"]),
        ])
    L.append(md_table(
        ["形态", "信号数", "信号区间", "止损宽(中位)", "次日开盘跳空(中位)",
         "MFE20中位", "20日内摸+10%", "20日收盘中位", "MFE60中位",
         "60日内先摸+10%", "先摸止损(+10档)"],
        rows))
    L.append("")

    L.append("读总览先记住一把尺子：同样是「先摸 +10%」，折合止损宽完全不同——"
             "平台约 2.7 倍止损宽、VCP 约 1.3 倍、trough 只有约 0.8 倍。"
             "trough 先摸 +10% 概率最高，很大一部分是止损放得远、且信号多在熊末反弹期，"
             "不能直接读成「trough 最赚钱」；比期望要回到 R 口径和组合报告。")
    L.append("")

    # 每套详解
    holding_advice = {
        "平台均衡": ("**持有期建议（参考，不是优化出来的退出规则）**：20~40 日是决策区——"
                     "捕获率在 40 日最高、收盘中位也在 40 日最高，拖到 60 日中位基本回到原点。"
                     "实操上 20 日还没摸到 +10% 的，要么认错要么降仓；摸到大涨幅的靠移动止盈留尾巴，"
                     "别指望死拿 60 日收盘。"),
        "VCP严格": ("**持有期建议（参考）**：这套要给时间，捕获率和收盘中位到 60 日还在改善，"
                    "20~40 日收盘中位几乎没动、主要靠少数赢家拉均值。适合预设 40~60 日观察窗 + 移动止盈，"
                    "用 5~10 日收盘正负来判生死会误杀。"),
        "trough长底部": ("**持有期建议（参考）**：主升段在前 20 日——20 日捕获率与收盘中位已接近峰值、"
                         "效率最高；40 日中位回落、60 日靠尾部赢家再抬起来。"
                         "20 日附近分批落袋/上移保护线，剩下的尾巴再谈 60 日。"),
    }
    state_reading = {
        "平台均衡": ("状态读法：震荡市（n=61）反而比强势市（n=184）摸得更高、收盘中位更好，"
                     "但先摸 +10% 概率只差 3 个百分点，样本也不大——别把「强势市才做平台」当铁律，"
                     "更像是强势市里确认价已经不便宜。熊末深跌只有 10 笔，不下结论。"),
        "VCP严格": ("状态读法：强势与震荡差别不大（先摸 +10% 49% vs 53%），状态不是这套的开关；"
                    "熊末深跌只有 5 笔且 20 日内无一摸 +10%，只能说熊末别硬找 VCP。"),
        "trough长底部": ("状态读法：这套天生是熊末形态——473/543 笔出在熊末深跌，强势市一笔都没有；"
                         "熊末的摸高概率和收盘中位都明显好于震荡（n=70）。震荡市里冒出来的 trough 信号要打折看。"),
    }
    usage = {
        "平台均衡": (
            "突破 60 日高后缩量回踩、确认日收盘就是参考价。止损窄（平台顶），"
            "适合用小风险博大涨幅：仓位按止损宽反比放大才有意义，"
            "但连亏串长是它的已知脾气（见组合报告），单笔别下重注到扛不住连亏。"),
        "VCP严格": (
            "趋势模板 + 逐次变浅的收缩 + 放量突破枢轴，信号日收盘是突破日收盘。"
            "原回测是次日开盘买，这里参考价锚信号日收盘、止损 −7.5%；"
            "实盘若次日高开太多，实际止损宽会被拉大，先看跳空列再决定追不追。"),
        "trough长底部": (
            "在 MA60 下方磨了 ≥60 日、相对大盘抗跌、温和放量站回 MA20 的长底部信号，"
            "多在熊市末期扎堆出现。止损宽是三套里最宽的，仓位必须按宽度缩；"
            "它更像「熊末相对强度名单」，主观复核重点是基本面有没有真坏。"),
    }
    for form in FORMS:
        g = det[det.form == form]
        L.append(f"## {form}（{len(g)} 笔信号）")
        L.append("")
        L.append(f"**怎么用**：{usage[form]}")
        L.append("")
        L.append(f"- 入场参考：信号日收盘；次日开盘跳空**中位 {pct(g.gap_next_open.median(), 2)}**，"
                 f"次日开盘已跌破止损位的占 {prob((g.next_open <= g.stop).mean())}（这类直接放弃或重估）。"
                 f"失效位 = 止损位，距参考价中位 {pct(-g.stop_width.median())}"
                 f"（四分位 {pct(-g.stop_width.quantile(.75))} ~ {pct(-g.stop_width.quantile(.25))}）。")
        L.append(f"- 预期涨幅先看中位别看均值：20 日内摸到过的最高涨幅中位 {pct(h(form, 20, 'mfe_median'))}，"
                 f"摸 +10% 的概率 {prob(h(form, 20, 'touch10_prob'))}；但 20 日收盘收益中位只有 "
                 f"{pct(h(form, 20, 'close_median'))}——摸到过 ≠ 拿得住，中间的差就是要靠移动止盈/分批落袋去抢的部分。")
        L.append("")
        rows = []
        for days in HORIZONS:
            r = hz.loc[(form, days)]
            rows.append([
                f"{days}日", int(r.n_complete),
                f"{pct(r.mfe_mean)} / {pct(r.mfe_median)}",
                f"{pct(r.mfe_p25)} ~ {pct(r.mfe_p75)}（p90 {pct(r.mfe_p90)}）",
                f"{pct(r.close_mean)} / {pct(r.close_median)}",
                prob(r.close_pos_prob),
                f"{prob(r.touch5_prob)} / {prob(r.touch10_prob)} / {prob(r.touch20_prob)}",
                f"{pct(r.mae_median)}（p10 {pct(r.mae_p10)}）",
                prob(r.stop_touch_prob),
                f"{pct(r.close_mean_nextopen)} / {pct(r.close_median_nextopen)}",
            ])
        L.append(md_table(
            ["持有", "完整n", "MFE均值/中位", "MFE四分位", "收盘收益均值/中位",
             "收盘为正", "摸+5/+10/+20%", "MAE中位(最差10%线)", "摸止损",
             "次日开盘口径收盘均值/中位"],
            rows))
        trunc = {d: int(hz.loc[(form, d), "n_truncated"]) for d in HORIZONS}
        L.append("")
        if all(v == 0 for v in trunc.values()):
            L.append("截断：本套信号到本地日线截止日全部有完整 60 日窗口，无截断排除。")
        else:
            L.append(f"截断（窗口不完整被排除）：{trunc}。")
        L.append("")
        rows = []
        for tp in TP_LEVELS:
            r = ft.loc[(form, tp)]
            rows.append([
                f"+{tp:.0%} vs 止损", prob(r.tp_first_prob), prob(r.sl_first_prob),
                prob(r.neither_prob), int(r.same_day_both_n),
                "—" if pd.isna(r.median_days_tp_first) else f"{r.median_days_tp_first:.0f}日",
                "—" if pd.isna(r.median_days_sl_first) else f"{r.median_days_sl_first:.0f}日",
            ])
        L.append("60 日内先摸哪边（同日双触按先止损计）：")
        L.append("")
        L.append(md_table(
            ["组合", "先止盈", "先止损", "都没摸", "同日双触笔数",
             "先止盈中位用时", "先止损中位用时"], rows))
        L.append("")
        # 持有期
        cap = {d: h(form, d, "capture_agg") for d in HORIZONS}
        cmean = {d: h(form, d, "close_mean") for d in HORIZONS}
        cmed = {d: h(form, d, "close_median") for d in HORIZONS}
        best_mean = max(HORIZONS, key=lambda d: cmean[d])
        mfe_day = g.loc[g.complete60, "mfe60_day"].median()
        L.append("**持有期怎么看**（MFE 捕获率 = 平均收盘收益 ÷ 平均 MFE，"
                 "粗略表示「摸到过的涨幅最后在收盘上留住了几成」）：")
        L.append("")
        L.append(md_table(
            ["持有", "收盘均值", "收盘中位", "MFE均值", "捕获率"],
            [[f"{d}日", pct(cmean[d]), pct(cmed[d]), pct(h(form, d, "mfe_mean")),
              f"{cap[d]:.0%}" if cap[d] == cap[d] else "—"] for d in HORIZONS]))
        L.append("")
        L.append(f"60 日内最高点出现的中位时点是第 {mfe_day:.0f} 个交易日；"
                 f"只看平均收盘收益，{best_mean} 日最高（{pct(cmean[best_mean])}），"
                 "但均值被少数大赢家拉着走，中位和捕获率才是日常体感，"
                 "。")
        L.append("")
        L.append(holding_advice[form])
        L.append("")
        # 状态分层
        L.append("**按市场状态分层**（状态取信号日前一交易日；n 小的状态只看方向）：")
        L.append("")
        rows = []
        for state in ["强势", "震荡", "熊末深跌", "未知"]:
            r = st.loc[(form, state)]
            if r.n_total == 0:
                rows.append([state, 0, "—", "—", "—", "—", "—"])
                continue
            rows.append([
                state, int(r.n_total), pct(r.mfe20_median),
                prob(r.touch10_20d_prob), pct(r.close20_median),
                prob(r.tp10_first_prob), prob(r.sl_first_prob_tp10),
            ])
        L.append(md_table(
            ["状态", "信号数", "MFE20中位", "20日内摸+10%", "20日收盘中位",
             "60日内先摸+10%", "先摸止损(+10档)"], rows))
        L.append("")
        L.append(state_reading[form])
        L.append("")
        L.append(f"![{form}随机6笔]({os.path.basename(case_paths[form])})")
        L.append("")

    # ---- 最近信号 ----
    L.append(f"## 2026 年以来的最近信号（价格到 {price_asof}）")
    L.append("")
    L.append("涨幅 = 最新收盘相对信号日收盘；「期间最高/最低」是信号后到本地日线截止日的 MFE/MAE"
             "（增量只更新了最新价，期间极值仍是本地口径）。跌破止损 = 最新价已在失效位下方。"
             "注意 2026 年这批信号大多已过 60 个交易日窗口，「至今涨幅」是事后回望、"
             "不是按止损/移动止盈纪律实际能拿到的收益；三套文件里最新信号分别是平台 "
             "2026-09-04、VCP 2026-04-24、trough 2026-08-03，之后没有新信号入选"
             "（live 严格口径另算，见下节）。")
    L.append("")
    for form in FORMS:
        sub = recent_df[recent_df.form == form].sort_values("date", ascending=False)
        L.append(f"### {form}：2026 年以来 {len(sub)} 笔")
        L.append("")
        if not len(sub):
            L.append("无。")
            L.append("")
            continue
        rows = [[
            r.date, r.sym, r.name, r.state, f"{r.ref_close:.2f}",
            f"{r.close_now:.2f}", pct(r.chg_since), pct(r.mfe_since),
            pct(r.mae_since), pct(-r.stop_width),
            "是" if r.below_stop else "否", int(r.trading_days_since),
        ] for r in sub.itertuples()]
        L.append(md_table(
            ["信号日", "代码", "名称", "状态", "参考价", "最新价", "至今涨幅",
             "期间最高", "期间最低", "止损距参考", "跌破止损", "已过交易日"], rows))
        L.append("")

    # ---- live 文件 ----
    L.append("## live 扫描文件（平台严格口径，和均衡档不是一回事）")
    L.append("")
    L.append("`live_signals_recent.csv` / `live_forming_recent.csv` 是**平台严格口径**的近期扫描结果，"
             "不是上面均衡档的信号，两个口径不要混着算概率。")
    L.append("")
    rows = []
    for s in live_sig.sort_values("confirm_date", ascending=False).itertuples():
        close_now, date_now, _ = updated(s.sym, s.last_close_qfq, s.last_date)
        rows.append([
            f"{s.confirm_date:%Y-%m-%d}", s.sym, s.name, s.struct,
            f"{s.entry_close_qfq:.2f}", f"{close_now:.2f}",
            pct(close_now / s.entry_close_qfq - 1), pct(-s.width),
        ])
    L.append(f"### 已确认信号 {len(live_sig)} 笔（确认日倒序，价格到 {price_asof}）")
    L.append("")
    L.append(md_table(
        ["确认日", "代码", "名称", "结构", "确认收盘", "最新价", "确认后涨幅", "止损距确认价"],
        rows))
    L.append("")
    form_end = live_form.last_date.max()
    L.append(f"### 形成中名单摘要（文件截止 {form_end:%Y-%m-%d}，未做增量重扫）")
    L.append("")
    L.append(f"- 共 {len(live_form)} 行、{live_form.sym.nunique()} 只股票（同一只股票多个突破日会重复出现），"
             f"突破日 {live_form.t0_date.min():%Y-%m-%d} ~ {live_form.t0_date.max():%Y-%m-%d}。")
    struct_counts = live_form.struct.value_counts()
    L.append("- 结构分布：" + "，".join(f"{k} {v} 行" for k, v in struct_counts.items()) + "。")
    L.append(f"- width_now（最新价相对突破前高点的位置）中位 {pct(live_form.width_now.median())}；"
             f"已跌回前高下方的 {int((live_form.width_now < 0).sum())} 行，"
             f"还在前高上方 0~6% 的 {int(live_form.width_now.between(0, 0.06).sum())} 行，"
             f"冲过头 >6% 的 {int((live_form.width_now > 0.06).sum())} 行。"
             "也就是说这份名单是宽口径候选池，不是「马上要确认」的短名单。")
    near = live_form[live_form.width_now.between(0, 0.06)
                     & (live_form.days_since_breakout >= 3)]
    L.append(f"- 只作描述性切片（不是新信号定义）：突破后 ≥3 日、且还站在前高上方 0~6% 的有 {len(near)} 行"
             f"（{near.sym.nunique()} 只），结构分布 "
             + "，".join(f"{k} {v}" for k, v in near.struct.value_counts().items())
             + "。真要盯，先看这批，再用均衡档的量能/箱体条件复核。")
    latest_t0 = live_form[live_form.t0_date == live_form.t0_date.max()]
    L.append(f"- 最近一个突破日 {live_form.t0_date.max():%Y-%m-%d} 有 {len(latest_t0)} 行新突破，"
             f"其中平台型 {int((latest_t0.struct == '平台型').sum())} 行、"
             f"加速末端 {int((latest_t0.struct == '加速末端').sum())} 行、"
             f"普通 {int((latest_t0.struct == '普通').sum())} 行。")
    L.append("")

    # ---- 小结（数字全部来自上表） ----
    L.append("## 小结：三套分别怎么用")
    L.append("")
    for form in FORMS:
        g = det[det.form == form]
        state_best = max(
            ["强势", "震荡", "熊末深跌"],
            key=lambda s: (st.loc[(form, s), "tp10_first_prob"]
                           if st.loc[(form, s), "n_total"] >= 20 else -1))
        L.append(
            f"- **{form}**：止损宽中位 {g.stop_width.median():.1%}，"
            f"20 日内摸 +10% 概率 {prob(h(form, 20, 'touch10_prob'))}、"
            f"60 日内先摸 +10% {prob(ft.loc[(form, 0.10), 'tp_first_prob'])} vs 先摸止损 "
            f"{prob(ft.loc[(form, 0.10), 'sl_first_prob'])}；"
            f"20 日收盘中位 {pct(h(form, 20, 'close_median'))}、60 日收盘中位 "
            f"{pct(h(form, 60, 'close_median'))}。"
            f"状态上「{state_best}」时先摸 +10% 的概率最高"
            f"（{prob(st.loc[(form, state_best), 'tp10_first_prob'])}，"
            f"n={int(st.loc[(form, state_best), 'n_total'])}），"
            "其余状态看上表，别拿小样本状态当开关。")
    L.append("")
    L.append("最后一句提醒：这份统计回答的是「信号出现后价格通常怎么走」，"
             "不回答「账户能赚多少」。仓位、组合截断、费用和涨跌停成交要看组合/可执行口径的报告；"
             "主观保留/放弃的决定，建议事前记录、事后和全名单对照，攒够样本再评估主观层到底加不加分。")
    L.append("")
    L.append("产出：`signal_reference.py`（可复跑）、`signal_reference_stats.csv`（全部统计长表，"
             "含 2026 年最近信号明细）、三张案例图 "
             "`signal_reference_cases_platform.png` / `signal_reference_cases_vcp.png` / "
             "`signal_reference_cases_trough.png`。")

    md_path = os.path.join(BASE, "signal_reference.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("已写", md_path, stats_path, list(case_paths.values()))

    # 核心数字打印（供汇报核对）
    for form in FORMS:
        print(f"\n== {form} n={len(det[det.form == form])}")
        for days in HORIZONS:
            r = hz.loc[(form, days)]
            print(f" {days:2d}日 n={int(r.n_complete)} MFE中位{pct(r.mfe_median)} "
                  f"摸+10 {prob(r.touch10_prob)} 收盘中位{pct(r.close_median)} "
                  f"均值{pct(r.close_mean)} 为正{prob(r.close_pos_prob)} "
                  f"MAE中位{pct(r.mae_median)} 捕获{r.capture_agg:.0%}")
        for tp in TP_LEVELS:
            r = ft.loc[(form, tp)]
            print(f" 先摸+{tp:.0%} {prob(r.tp_first_prob)} 先止损{prob(r.sl_first_prob)} "
                  f"都没{prob(r.neither_prob)} 双触{int(r.same_day_both_n)}")
        for state in ["强势", "震荡", "熊末深跌", "未知"]:
            r = st.loc[(form, state)]
            if r.n_total:
                print(f" {state} n={int(r.n_total)} MFE20中位{pct(r.mfe20_median)} "
                      f"摸+10(20d){prob(r.touch10_20d_prob)} 收盘20中位{pct(r.close20_median)} "
                      f"先摸+10 {prob(r.tp10_first_prob)}")


if __name__ == "__main__":
    main()
