"""回踩事件检测 + 形态分类（T 日收盘判定，不含未来信息）。

产出 02_build/pullback_events.parquet
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_panel as LP  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = LP.ROOT
OUT = os.path.join(ROOT, "02_build")
os.makedirs(OUT, exist_ok=True)

START = "2009-06-01"
MIN_HOLD_GAP = 20      # 非重叠：同股 20 交易日内只取首个信号

# 回踩
DD_MIN, DD_MAX = -0.12, -0.03
DSC_MIN, DSC_MAX = 3, 20
VOLR_MAX = 0.85
# 个股强度
RANK_MIN = 0.70
DD60_MIN = -0.20

LABELS = {0: "X", 1: "A", 2: "B", 3: "C", 4: "D", 5: "E", 6: "F",
          7: "G", 8: "H", 9: "I"}
NAMES = {
    "A": "浅踩MA10", "B": "深踩MA20收回", "C": "缩量横盘",
    "D": "快速V反", "E": "破位MA20", "F": "反复缠绕",
    "G": "回落MA20上沿", "H": "放量回踩", "I": "常态量回踩", "X": "其他",
}


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    panels = LP.load(start=START)
    close, high, low, open_ = panels["close"], panels["high"], panels["low"], panels["open"]
    vol = panels["volume"]
    codes = list(close.columns)
    if limit:
        codes = codes[:limit]
        close, high, low = close[codes], high[codes], low[codes]
        open_, vol = open_[codes], vol[codes]
    dates = close.index
    T, N = close.shape
    print(f"面板 {T} 交易日 × {N} 只 | {dates.min().date()} ~ {dates.max().date()}",
          flush=True)

    C = close.to_numpy(dtype="float32")
    H = high.to_numpy(dtype="float32")
    L = low.to_numpy(dtype="float32")
    O = open_.to_numpy(dtype="float32")
    V = vol.to_numpy(dtype="float32")

    def roll_mean(df, w):
        return df.rolling(w, min_periods=w).mean().to_numpy(dtype="float32")

    ma10 = roll_mean(close, 10)
    ma20 = roll_mean(close, 20)
    ma60 = roll_mean(close, 60)
    high20 = close.rolling(20, min_periods=20).max().to_numpy(dtype="float32")
    high60 = close.rolling(60, min_periods=60).max().to_numpy(dtype="float32")
    ret1 = close.pct_change(1).to_numpy(dtype="float32")
    ret20 = close.pct_change(20).to_numpy(dtype="float32")
    vol3 = roll_mean(vol, 3)
    vol20 = roll_mean(vol, 20)
    volma5 = roll_mean(vol, 5)
    volratio = vol3 / np.roll(vol20, 3, axis=0)
    volratio[:3] = np.nan

    rng = ((high - low) / close.shift(1)).to_numpy(dtype="float32")
    rng5 = pd.DataFrame(rng).rolling(5, min_periods=5).mean().to_numpy(dtype="float32")
    rng20p = (pd.DataFrame(rng).shift(5).rolling(20, min_periods=20).mean()
              .to_numpy(dtype="float32"))
    dsh = LP.days_since_high(close, 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = C / high20 - 1
        dd60 = C / high60 - 1
        lower_shadow = (C - L) / np.where((H - L) > 0, H - L, np.nan)
    near_ma20 = (np.abs(C / ma20 - 1) < 0.02).astype("float32")
    cnt_near20 = (pd.DataFrame(near_ma20).rolling(20, min_periods=20).sum()
                  .to_numpy(dtype="float32"))
    below2 = (C < ma20) & (np.roll(C, 1, axis=0) < np.roll(ma20, 1, axis=0))

    print("计算板块映射 ...", flush=True)
    own = pd.read_parquet(os.path.join(ROOT, "01_data", "stock_sector.parquet"))
    own = own[own.code.isin(set(codes))]
    sec_strong, sec_ret, n_ok = LP.sector_maps(dates, codes)
    print(f"  已映射 {n_ok} 列（{len(dates)} 日）", flush=True)
    ra = LP.sector_rank(pd.DataFrame(ret20, index=dates, columns=codes), codes, own)
    rs = ret20 - sec_ret

    print("筛选回踩事件 ...", flush=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        base = (
            sec_strong
            & (C > ma60) & (ma20 > ma60)
            & (rs > 0) & (ra >= RANK_MIN)
            & (dd60 >= DD60_MIN)
            & (dd <= DD_MAX) & (dd >= DD_MIN)
            & (dsh >= DSC_MIN) & (dsh <= DSC_MAX)
            & np.isfinite(C) & np.isfinite(ma60) & np.isfinite(dd)
        )
    print(f"  候选池 {int(base.sum()):,} 个（股票-日，含量能前）", flush=True)

    lowvol = volratio < VOLR_MAX
    prev_ret = np.roll(ret1, 1, axis=0)
    prev_V = np.roll(V, 1, axis=0)
    prev_volma5 = np.roll(volma5, 1, axis=0)
    prev_C = np.roll(C, 1, axis=0)
    prev_O = np.roll(O, 1, axis=0)

    # ---------- 形态分类：优先级 D > B > A > C > G > E > F > I > H > X ----------
    lab = np.zeros((T, N), dtype="uint8")
    dist_ma10 = C / ma10 - 1
    dist_ma20 = C / ma20 - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        cH = base & (volratio >= 1.30) & (C > ma20)
        cI = base & (volratio >= VOLR_MAX) & (volratio < 1.30) & (C > ma20)
        cF = base & (cnt_near20 >= 6)
        cE = base & (C < ma20) & below2
        cG = base & lowvol & (C > ma20) & (dist_ma20 <= 0.035) & (C < ma10 * 0.97)
        cC = base & lowvol & (C <= ma10) & (C >= ma20) & \
             (rng5 < 0.80 * rng20p) & (volratio < 0.70)
        cA = base & lowvol & (np.abs(dist_ma10) <= 0.03) & (C > ma20) & \
             (L <= ma10 * 1.015) & (dd >= -0.08)
        cB = base & (L < ma20 * 0.98) & (C > ma20) & \
             (V > 1.2 * volma5) & (lower_shadow > 0.45)
        cD = base & (prev_ret < -0.035) & (prev_V > 1.5 * prev_volma5) & \
             (C > (prev_C + prev_O) / 2)

    lab[cH] = 8
    lab[cI] = 9
    lab[cF] = 6
    lab[cE] = 5
    lab[cG] = 7
    lab[cC] = 3
    lab[cA] = 1
    lab[cB] = 2
    lab[cD] = 4

    print("非重叠抽样 ...", flush=True)
    ii, jj = np.where(base)
    order = np.lexsort((jj, ii))
    ii, jj = ii[order], jj[order]
    last = np.full(N, -10 ** 9)
    rows = []
    sec_of = dict(zip(own.code, own.sector_name))
    for a, b in zip(ii, jj):
        if a - last[b] < MIN_HOLD_GAP:
            continue
        last[b] = a
        rows.append((a, b))
    print(f"  去重后 {len(rows):,} 个事件", flush=True)

    ai = np.array([r[0] for r in rows])
    bj = np.array([r[1] for r in rows])
    sec_code = dict(zip(own.code, own.sector))

    ev = pd.DataFrame({
        "date": dates[ai],
        "code": [codes[x] for x in bj],
        "sector": [sec_code.get(codes[x], "") for x in bj],
        "sector_name": [sec_of.get(codes[x], "") for x in bj],
        "label": [LABELS[int(lab[a, b])] for a, b in zip(ai, bj)],
        "close": C[ai, bj],
        "dd": dd[ai, bj],
        "dd60": dd60[ai, bj],
        "days_since_high": dsh[ai, bj],
        "volratio": volratio[ai, bj],
        "rs": rs[ai, bj],
        "rank_in_sector": ra[ai, bj],
        "ret20": ret20[ai, bj],
        "sector_ret20": sec_ret[ai, bj],
        "ma10": ma10[ai, bj],
        "ma20": ma20[ai, bj],
        "ma60": ma60[ai, bj],
        "dist_ma10": (C[ai, bj] / ma10[ai, bj] - 1),
        "dist_ma20": (C[ai, bj] / ma20[ai, bj] - 1),
        "lower_shadow": lower_shadow[ai, bj],
        "rng5": rng5[ai, bj],
    })
    ev.to_parquet(os.path.join(OUT, "pullback_events.parquet"), index=False)

    print("\n=== 事件统计 ===")
    print(f"总事件 {len(ev):,} | 覆盖股票 {ev.code.nunique()} | "
          f"覆盖板块 {ev.sector_name.nunique()}")
    print("\n形态分布:")
    vc = ev.label.value_counts()
    for k in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "X"]:
        if k in vc:
            print(f"  {k} {NAMES[k]:<14} {vc[k]:>7,}  {vc[k]/len(ev)*100:5.1f}%")
    print("\n按年:")
    yr = ev.date.dt.year.value_counts().sort_index()
    print("  " + "  ".join(f"{y}:{c}" for y, c in yr.items()))


if __name__ == "__main__":
    main()
