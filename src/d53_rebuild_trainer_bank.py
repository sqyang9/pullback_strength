# -*- coding: utf-8 -*-
"""
d53 — 用修复口径重建盘感训练器题库（2026-11-08）

出发点仍然是唯一母题：突破前高 → 缩量收缩回踩 → 3–5% 窄止损介入 → 后面有一定涨幅。
本脚本只换「应用背后的数据」，不往应用里放任何研究结论或过程文字。

与旧 build_bank.py 的区别（全部来自 d50_fix_price_base.py 的修复）：
  1. 事件表从 05_breakout_setup/setup_events_scored.parquet 换成 00_fix/signals_fixed.parquet；
  2. 题库只收 strict=True（T1 收盘 < T0 收盘的真回踩）；
  3. 价格从后复权换成「未复权真实价 + 纯乘性公司行动因子还原」的 adj 坐标；
  4. 首破锚点、3–5% 窄止损、缩量/波动压缩阈值都在真实尺度上重新判定；
  5. 除权/异常跳变窗口已剔除；特征全部用 adj 序列在 T1 及之前重算，不复用旧 features.parquet。

价格编码精度由旧版的 ×100 提到 ×10000（真实价格里有 1 元出头的低价股，
×100 的 1 分钱粒度会让 TR/ATR20、ATR5/ATR20 比值失真约 0.1）；
浏览器版与小程序绘图模块的 decode 同步按 10000 还原，字段契约不变。

输出（字段契约与旧题库完全一致，前端无需改结构）：
  pullback-trainer/data/bank_pre.js / bank_post.js                 小程序内置 240 题
  pullback-trainer-web/data/bank_pre_web.js / bank_post_web.js     浏览器版 final + shape 各 240 题
  pullback-trainer-local/server/*.jsonl                            全量 2181 题
旧版 4 个小题库文件备份到 pullback-trainer-local/backup_v1/。

用法：
  <python312> src/d53_rebuild_trainer_bank.py
"""
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
import d50_fix_price_base as d50  # noqa: E402  —— 复用 load_raw / build_adj，保证与 d50 同一价格坐标

ROOT = r'E:\00_programing\A股数据\research\pullback_strength'
FIX = os.path.join(ROOT, '00_fix')
PRE_STRUCT_PQ = os.path.join(FIX, 'signals_pre_struct.parquet')  # d55 落盘的 T0 前置结构
CLAW = r'C:\Users\003905\WorkBuddy\Claw'
PROJ = os.path.join(CLAW, 'pullback-trainer')
WEB = os.path.join(CLAW, 'pullback-trainer-web')
LOCAL = os.path.join(CLAW, 'pullback-trainer-local')
SRV = os.path.join(LOCAL, 'server')
BACKUP = os.path.join(LOCAL, 'backup_v1')

PRE_N, POST_N, TRAIL, HOLD = 70, 60, 0.15, 60
SIZE, SEED = 240, 20261108

FORBIDDEN_IN_PRE = {'post', 'mfe', 'mfeDay', 'mfeClose', 'mae', 'p20', 'r', 'R',
                    'hold', 'exit', 'exitPx', 'outcome', 'trailLine', 'verdict',
                    'mfeHold', 'mfeHoldDay', 'mfeAfterExit', 'settled',
                    'barsAvail', 'exitStop'}


PRICE_SCALE = 10000.0   # 真实价格里有 1 元出头的低价股，×100 会让 TR/ATR 比值失真，改 0.0001 元粒度


def enc_bars(dates, o, h, l, c, v):
    """'YYYYMMDD,O,H,L,C,V' 用 ; 连接，价格 ×10000、量 /1000 取整；绘图模块按同一尺度解码。"""
    def iv(x, mul=PRICE_SCALE):
        try:
            f = float(x)
            return int(round(f * mul)) if np.isfinite(f) else 0
        except (TypeError, ValueError):
            return 0
    out = []
    for k in range(len(dates)):
        d = str(dates[k])[:10].replace('-', '')
        out.append('%s,%d,%d,%d,%d,%d' % (
            d, iv(o[k]), iv(h[k]), iv(l[k]), iv(c[k]), iv(v[k], 0.001)))
    return ';'.join(out)


def simulate(entry, pivot, o, l, c):
    """逐字沿用 d22_trailing.py 的出场口径：昨日 stop 判今日 low，今日收盘更新水位（明日生效）。"""
    rs = entry - pivot
    if not (rs > 0):
        return None
    stop, hw = pivot, entry
    line = []
    n = min(HOLD, len(c))
    full = len(c) >= HOLD
    for k in range(n):
        cl, lo = float(c[k]), float(l[k])
        if not np.isfinite(cl):
            break
        if np.isfinite(lo) and lo < stop:
            op = float(o[k])
            px = op if (np.isfinite(op) and op < stop) else stop
            return ((px - entry) / rs, k + 1, 'trail', px, line, True)
        hw = max(hw, cl)
        nxt = hw * (1 - TRAIL)
        if nxt > stop:
            stop = nxt
        line.append(round(stop, 4))
    last = None
    for k in range(n - 1, -1, -1):
        if np.isfinite(float(c[k])):
            last = float(c[k])
            break
    if last is None:
        return None
    return ((last - entry) / rs, n, 'time' if full else 'open', last, line, full)


def fmt(x, nd=4):
    try:
        f = float(x)
        return round(f, nd) if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def series_of(adj):
    c, h, l, o, v = adj['c'], adj['h'], adj['l'], adj['o'], adj['v']
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    S = pd.Series
    ema12 = S(c).ewm(span=12, adjust=False).mean().to_numpy()
    ema26 = S(c).ewm(span=26, adjust=False).mean().to_numpy()
    dif = ema12 - ema26
    dea = S(dif).ewm(span=9, adjust=False).mean().to_numpy()
    return dict(
        c=c, h=h, l=l, o=o, v=v,
        ma20=S(c).rolling(20).mean().to_numpy(),
        atr20=S(tr).rolling(20).mean().to_numpy(),
        vol20=S(v).rolling(20).mean().to_numpy(),
        vol5=S(v).rolling(5).mean().to_numpy(),
        dif=dif, dea=dea)


def compute_feats(sr, i, j, P, row, nsig):
    """全部只用 T1(j) 及之前的数据，口径同 d16_features.py，但坐标换成修复后的 adj。"""
    c, h, l, v = sr['c'], sr['h'], sr['l'], sr['v']
    box_hi = float(np.max(h[i - 60:i])) if i >= 60 else np.nan
    box_lo = float(np.min(l[i - 60:i])) if i >= 60 else np.nan
    ph_idx = i - 60 + int(np.argmax(h[i - 60:i])) if i >= 60 else i
    hi250 = float(np.nanmax(h[max(0, i - 250):i])) if i > 30 else np.nan
    f = {
        'box_h60': fmt(row['box60']),
        'atr_pct': fmt(sr['atr20'][j] / c[j]) if np.isfinite(sr['atr20'][j]) else None,
        'ma20_gap': fmt(c[j] / sr['ma20'][j] - 1) if np.isfinite(sr['ma20'][j]) else None,
        'pull_depth': fmt(l[j] / P - 1),
        'ph_age': int(j - ph_idx),
        'vol_shrink': fmt(v[j] / v[i]) if v[i] > 0 else None,
        'brk_gain': fmt(c[i] / P - 1),
        'brk_vol': fmt(v[i] / sr['vol20'][i]) if np.isfinite(sr['vol20'][i]) and sr['vol20'][i] > 0 else None,
        't0_t1_gain': fmt(c[j] / c[i] - 1),
        't1_range': fmt((h[j] - l[j]) / c[j]),
        'macd_hist': fmt((sr['dif'][j] - sr['dea'][j]) / c[j]),
        'new_high250': float(c[i] >= hi250 * .999) if np.isfinite(hi250) else None,
        'ret60_pre': fmt(c[j] / c[j - 60] - 1) if j >= 60 else None,
        'pos_in_box': fmt((c[i] - box_lo) / (box_hi - box_lo)) if box_hi > box_lo else None,
        'tests60': int(np.sum(h[i - 60:i] >= P * .97)) if i >= 60 else None,
        'n_sig': int(nsig),
        'vol5_20': fmt(sr['vol5'][j] / sr['vol20'][j])
                   if np.isfinite(sr['vol20'][j]) and sr['vol20'][j] > 0 else None,
        # 板块/基准相对强度不纳入本次口径（旧标签不可靠），留空即可
        'sec_ret20': None,
        'rs_vs_bench': None,
        'volRatio': fmt(row['vol_ratio']),
        'trRatio': fmt(row['tr_ratio']),
        'atr5Ratio': fmt(row['atr5_ratio']),
        'daysWait': int(row['days_wait']),
        'widthAtr': fmt(row['width_atr']),
        'sector': '',
    }
    return f


def build_case(row, sr, ds, adj, sym, mkt, cid, nsig, ps=None):
    d0, d1 = str(row['d0'])[:10], str(row['d1'])[:10]
    didx = {d: k for k, d in enumerate(ds)}
    i, j = didx.get(d0), didx.get(d1)
    if i is None or j is None or j <= i:
        return None
    E, P = float(row['entry']), float(row['pivot'])
    if not (E > P > 0):
        return None
    W = float(row['width'])

    post = slice(j + 1, j + 1 + POST_N)
    post_o, post_h = adj['o'][post], adj['h'][post]
    post_l, post_c, post_v = adj['l'][post], adj['c'][post], adj['v'][post]
    post_d = ds[post]
    if len(post_c) < 1:
        return None

    a = max(0, j - PRE_N + 1)
    pre = slice(a, j + 1)
    f = compute_feats(sr, i, j, P, row, nsig)

    pre_obj = {
        'id': cid, 'sym': sym, 'mkt': mkt, 'd0': d0, 'd1': d1,
        'year': int(d1[:4]),
        'pivot': round(P, 4), 'entry': round(E, 4), 'width': round(W, 6),
        'isBest': True,          # 修复口径下的确认信号：strict + 3–5% 真实尺度窄止损
        'preStruct': ps or {'tag': '未知', 'run': None, 'box': None, 'nlim': 0},
        'feat': f,
        'pre': enc_bars(ds[a:j + 1], adj['o'][pre], adj['h'][pre],
                        adj['l'][pre], adj['c'][pre], adj['v'][pre]),
    }

    sim = simulate(E, P, post_o, post_l, post_c)
    if sim is None:
        return None
    R, hold, exit_type, exit_px, trail_line, settled = sim

    def max_with_day(arr):
        a = np.asarray([float(x) for x in arr], dtype=float)
        ok = np.isfinite(a)
        if not ok.any():
            return None, 0
        idx = int(np.argmax(np.where(ok, a, -np.inf)))
        return float(a[idx]), idx + 1

    highs = np.asarray(post_h, dtype=float)
    lows = np.asarray(post_l, dtype=float)
    closes = np.asarray([x for x in post_c if np.isfinite(float(x))], dtype=float)
    hold_hi, hold_hi_day = max_with_day(highs[:hold])
    mfe_hold = (hold_hi / E - 1) if hold_hi is not None else None
    win_hi, mfe_day = max_with_day(highs)
    mfe = (win_hi / E - 1) if win_hi is not None else None
    mae = (float(np.nanmin(lows)) / E - 1) if len(lows) and np.isfinite(np.nanmin(lows)) else None
    mfe_close = float(np.max(closes)) / E - 1 if len(closes) else None
    p20 = (float(post_c[19]) / E - 1) if len(post_c) >= 20 and np.isfinite(float(post_c[19])) else None
    eff = ([round(P, 4)] + [round(x, 4) for x in trail_line])[:hold]

    outcome = 'big' if R >= 3 else ('small' if R > 0 else 'loss')
    post_obj = {
        'id': cid,
        'post': enc_bars(post_d, post_o, post_h, post_l, post_c, post_v),
        'mfe': round(mfe, 6) if mfe is not None else None,
        'mfeDay': mfe_day,
        'mfeHold': round(mfe_hold, 6) if mfe_hold is not None else None,
        'mfeHoldDay': hold_hi_day,
        'mfeAfterExit': bool(settled and mfe_day > hold),
        'mfeClose': round(mfe_close, 6) if mfe_close is not None else None,
        'mae': round(mae, 6) if mae is not None else None,
        'p20': round(p20, 6) if p20 is not None else None,
        'r': round(R, 4), 'hold': hold, 'exit': exit_type,
        'exitPx': round(exit_px, 4),
        'exitStop': eff[hold - 1] if eff else None,
        'trailLine': eff, 'settled': settled,
        'barsAvail': len(post_c), 'outcome': outcome,
    }
    return pre_obj, post_obj


def pick_by_year(cands, quota, rng):
    by_year = {}
    for c in cands:
        by_year.setdefault(c[0]['year'], []).append(c)
    for y in by_year:
        rng.shuffle(by_year[y])
    years = sorted(by_year.keys())
    if not years:
        return []
    out, turn = [], 0
    while len(out) < quota and any(by_year.values()):
        y = years[turn % len(years)]
        if by_year[y]:
            out.append(by_year[y].pop())
        turn += 1
        if turn > quota * len(years) * 4:
            break
    return out


def pool_stat(cases):
    rs = [c[1]['r'] for c in cases if c[1]['r'] is not None]
    n = max(1, len(cases))
    return {'n': len(cases),
            'winRate': round(sum(1 for r in rs if r > 0) / max(1, len(rs)), 4),
            'rPerTrade': round(float(np.mean(rs)), 4) if rs else 0,
            'bigPct': round(sum(1 for c in cases if c[1]['outcome'] == 'big') / n, 4),
            'lossPct': round(sum(1 for c in cases if c[1]['outcome'] == 'loss') / n, 4)}


def backup_old():
    """只备份 4 个小题库（可随时对照旧口径），118MB 的全量 jsonl 可由旧 build_bank.py 重跑。"""
    os.makedirs(BACKUP, exist_ok=True)
    pairs = [
        (os.path.join(PROJ, 'data', 'bank_pre.js'), 'bank_pre.js'),
        (os.path.join(PROJ, 'data', 'bank_post.js'), 'bank_post.js'),
        (os.path.join(WEB, 'data', 'bank_pre_web.js'), 'bank_pre_web.js'),
        (os.path.join(WEB, 'data', 'bank_post_web.js'), 'bank_post_web.js'),
    ]
    import shutil
    n = 0
    for src, name in pairs:
        dst = os.path.join(BACKUP, name)
        # 备份只在第一次运行时写入；重跑不得用新题库覆盖旧口径备份
        if os.path.exists(src) and not (os.path.exists(dst) and os.path.getsize(dst) > 0):
            shutil.copy2(src, dst)
            n += 1
    print('旧题库已备份 %d 个文件 -> %s' % (n, BACKUP), flush=True)


def main():
    t0 = time.time()
    backup_old()
    ev = pd.read_parquet(os.path.join(FIX, 'signals_fixed.parquet'))
    total_events = int(len(ev))
    psdf = pd.read_parquet(PRE_STRUCT_PQ)
    PS = {(str(r['sym']), str(r['d0'])[:10], str(r['d1'])[:10]):
          dict(tag=str(r['pre_struct']), run=round(float(r['pre_run60']), 4),
               box=round(float(r['pre_box60']), 4), nlim=int(r['pre_nlim20']))
          for _, r in psdf.iterrows()}
    print('前置结构字段已载入 %d 笔' % len(PS), flush=True)
    df = ev[ev.strict].copy().reset_index(drop=True)
    nsig_by_date = df.groupby('d1').size().to_dict()
    print('修复口径事件：全部 %d / 严格回踩 %d' % (total_events, len(df)), flush=True)

    by_sym = {k: g for k, g in df.groupby('sym')}
    cases, errs = [], []
    for k, (sym, g) in enumerate(by_sym.items(), 1):
        mkt = str(g['mkt'].iloc[0])
        fp = os.path.join(d50.RAW, mkt, sym + '.parquet')
        try:
            m = d50.load_raw(mkt, sym, fp)
            if m is None:
                continue
            adj, _ = d50.build_adj(m)
            ds = m['d'].tolist()
            sr = series_of(adj)
            for _, row in g.iterrows():
                cid = 'f%05d' % (len(cases) + 1)
                built = build_case(row, sr, ds, adj, sym, mkt, cid,
                                   nsig_by_date.get(str(row['d1'])[:10], 1),
                                   PS.get((sym, str(row['d0'])[:10], str(row['d1'])[:10])))
                if built:
                    cases.append(built)
        except Exception as e:
            errs.append('%s %s: %s' % (sym, type(e).__name__, e))
        if k % 400 == 0:
            print('  %d/%d 只，累计 %d 题，%.0fs' % (k, len(by_sym), len(cases), time.time() - t0), flush=True)
    print('扫描完成：%d 只股票 / %d 道可用题 / %d 个错误 / %.0fs'
          % (len(by_sym), len(cases), len(errs), time.time() - t0), flush=True)
    if errs:
        print('错误样例：', errs[:5], flush=True)
    if not cases:
        raise RuntimeError('没有生成任何题目')

    # ---- 防未来函数自检 ----
    for pre, post in cases:
        d1 = pre['d1'].replace('-', '')
        pds = [x.split(',')[0] for x in pre['pre'].split(';')]
        assert pds and pds[-1] == d1 and max(pds) <= d1, 'pre 段含未来日期'
        assert not (FORBIDDEN_IN_PRE & set(pre.keys())), 'pre 段含结果字段'
        assert post['post'].split(';')[0].split(',')[0] > d1, 'post 段起点错误'
        assert len(post['trailLine']) <= post['hold'], '保护线超过持仓天数'
    print('自检通过：pre<=T1、post>T1、pre 无结果字段、保护线对齐', flush=True)

    # ---- 抽样：final 自然分布 / shape 1:1:1 ----
    rng = random.Random(SEED)
    years = sorted({c[0]['year'] for c in cases})
    final_pool = cases[:]
    rng.shuffle(final_pool)
    cases_final = final_pool[:min(SIZE, len(final_pool))]

    groups = {}
    for c in cases:
        groups.setdefault(c[1]['outcome'], []).append(c)
    q = max(1, SIZE // 3)
    cases_shape = []
    for key in ('big', 'small', 'loss'):
        cases_shape += pick_by_year(groups.get(key, []), q, rng)
    used = {c[0]['id'] for c in cases_shape}
    rest = [c for c in cases if c[0]['id'] not in used]
    rng.shuffle(rest)
    cases_shape = (cases_shape + rest[:max(0, SIZE - len(cases_shape))])[:SIZE]
    rng.shuffle(cases_shape)

    # 「仅压缩平台」硬口径：从落盘字段过滤，按自然结局分布抽题，不配平
    platform_pool = [c for c in cases if c[0]['preStruct']['tag'] == '压缩平台']
    rng.shuffle(platform_pool)
    cases_platform = platform_pool[:min(SIZE, len(platform_pool))]
    print('前置结构：压缩平台 %d 题 / 加速末端 %d 题，platform 池抽 %d 题'
          % (len(platform_pool),
             sum(1 for c in cases if c[0]['preStruct']['tag'] == '加速末端'),
             len(cases_platform)), flush=True)

    settled_n = sum(1 for _, q in cases if q['settled'])
    meta = {
        'builtAt': time.strftime('%Y-%m-%d %H:%M:%S'),
        'seed': SEED, 'pool': 'final',
        'dataVersion': 'fix-2026-11-08',
        'priceBase': '未复权真实价 + 纯乘性公司行动还原（最新日等于真实价）',
        'source': '00_fix/signals_fixed.parquet（strict=True）',
        'totalEvents': total_events,
        'scannedEvents': len(cases),
        'bankSize': len(cases_final),
        'years': years,
        'preBars': PRE_N, 'postBars': POST_N, 'trail': TRAIL, 'hold': HOLD,
        'strategy': '首破60日前高 → 收盘真回踩 → 缩量+波动压缩 → 3–5%真实尺度窄止损压前高 → 15%移动止盈/60日',
        'benchmark': {'trades': len(cases),
                      'winRate': pool_stat(cases)['winRate'],
                      'rPerTrade': pool_stat(cases)['rPerTrade']},
        'mix': False, 'defaultMode': 'final',
        'modes': {
            'final': {'label': '定稿信号 · 自然分布', 'size': len(cases_final),
                      'desc': '修复口径的严格回踩信号，按真实结局/年份分布抽题'},
            'shape': {'label': '形态辨认 · 1:1:1', 'size': len(cases_shape),
                      'desc': '大赢/小赢/止损各三分之一，只练形态辨认，命中率不代表真实分布'},
            'platform': {'label': '压缩平台 · 硬口径', 'size': len(cases_platform),
                         'desc': '只收 T0 前为压缩平台的题（剔除大涨后加速末端），按自然分布抽题；'
                                 '默认模式不变，这一池用来对照「形态是否真的更干净」'},
        },
        'shapeSize': len(cases_shape),
        'platformSize': len(cases_platform),
        'preStructVersion': '2026-11-09',
        'preStructDist': {t: sum(1 for c in cases if c[0]['preStruct']['tag'] == t)
                          for t in ('压缩平台', '普通', '加速末端', '未知')},
        'settledCount': settled_n, 'openCount': len(cases) - settled_n,
        'poolStats': {'all': pool_stat(cases), 'best': pool_stat(cases),
                      'final': pool_stat(cases), 'shape': pool_stat(cases_shape),
                      'platform': pool_stat(cases_platform),
                      'bank': pool_stat(cases_final)},
    }

    # ---- 小程序内置题库 ----
    ddir = os.path.join(PROJ, 'data')
    os.makedirs(ddir, exist_ok=True)
    with open(os.path.join(ddir, 'bank_pre.js'), 'w', encoding='utf-8') as f:
        f.write('// 自动生成，请勿手改。盲测段：只含 T1 及之前数据。\n')
        f.write('module.exports = ' + json.dumps(
            {'meta': meta, 'cases': [p for p, _ in cases_final]},
            ensure_ascii=False, separators=(',', ':')) + ';\n')
    with open(os.path.join(ddir, 'bank_post.js'), 'w', encoding='utf-8') as f:
        f.write('// 自动生成，请勿手改。揭晓段：仅在用户点击买/不买后才 require。\n')
        f.write('module.exports = ' + json.dumps(
            {p['id']: q for p, q in cases_final},
            ensure_ascii=False, separators=(',', ':')) + ';\n')

    # ---- 浏览器版双模式题库 ----
    wdir = os.path.join(WEB, 'data')
    os.makedirs(wdir, exist_ok=True)
    web_pre = {'meta': meta, 'cases': [p for p, _ in cases_final],
               'casesShape': [p for p, _ in cases_shape],
               'casesPlatform': [p for p, _ in cases_platform]}
    web_post = {p['id']: q for p, q in cases_final + cases_shape + cases_platform}
    with open(os.path.join(wdir, 'bank_pre_web.js'), 'w', encoding='utf-8') as f:
        f.write('// 自动生成，请勿手改。盲测段：只含 T1 及之前数据；含 final/shape/platform 三套模式。\n')
        f.write('window.__BANK_PRE__ = ' + json.dumps(
            web_pre, ensure_ascii=False, separators=(',', ':')) + ';\n')
    with open(os.path.join(wdir, 'bank_post_web.js'), 'w', encoding='utf-8') as f:
        f.write('// 自动生成，请勿手改。揭晓段：仅在用户点击买/不买后才动态加载。\n')
        f.write('window.__BANK_POST__ = ' + json.dumps(
            web_post, ensure_ascii=False, separators=(',', ':')) + ';\n')

    # ---- 全量服务端题库（pre / post 物理分离） ----
    os.makedirs(SRV, exist_ok=True)
    fp_pre = os.path.join(SRV, 'bank_all_pre.jsonl')
    fp_post = os.path.join(SRV, 'bank_all_post.jsonl')
    idx = {}
    with open(fp_pre, 'wb') as fa, open(fp_post, 'wb') as fb:
        for pre_obj, post_obj in cases:
            la = (json.dumps(pre_obj, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
            lb = (json.dumps(post_obj, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
            idx[pre_obj['id']] = [fa.tell(), fb.tell()]
            fa.write(la)
            fb.write(lb)
    with open(os.path.join(SRV, 'bank_index.json'), 'w', encoding='utf-8') as f:
        json.dump({'meta': meta, 'ids': list(idx.keys()), 'offset': idx}, f,
                  ensure_ascii=False, separators=(',', ':'))

    stat = {
        'builtAt': meta['builtAt'], 'dataVersion': meta['dataVersion'],
        'totalEvents': total_events, 'usable': len(cases),
        'bankSize': len(cases_final), 'shapeSize': len(cases_shape),
        'platformSize': len(cases_platform),
        'preStructDist': meta['preStructDist'],
        'seed': SEED, 'years': years,
        'bankOutcome': {k: sum(1 for _, q in cases_final if q['outcome'] == k)
                        for k in ('big', 'small', 'loss')},
        'shapeOutcome': {k: sum(1 for _, q in cases_shape if q['outcome'] == k)
                         for k in ('big', 'small', 'loss')},
        'allOutcome': {k: sum(1 for _, q in cases if q['outcome'] == k)
                       for k in ('big', 'small', 'loss')},
        'poolStats': meta['poolStats'], 'settledCount': settled_n,
        'openCount': len(cases) - settled_n, 'errors': errs,
        'noFutureData': True,
        'preWebKB': round(os.path.getsize(os.path.join(wdir, 'bank_pre_web.js')) / 1024),
        'postWebKB': round(os.path.getsize(os.path.join(wdir, 'bank_post_web.js')) / 1024),
        'serverPreMB': round(os.path.getsize(fp_pre) / 1e6, 1),
        'serverPostMB': round(os.path.getsize(fp_post) / 1e6, 1),
    }
    with open(os.path.join(PROJ, 'tools', 'bank_report.json'), 'w', encoding='utf-8') as f:
        json.dump(stat, f, ensure_ascii=False, indent=2)
    with open(os.path.join(FIX, 'bank_rebuild_report.json'), 'w', encoding='utf-8') as f:
        json.dump(stat, f, ensure_ascii=False, indent=2)
    print('题库报告：', json.dumps(stat, ensure_ascii=False), flush=True)
    print('完成，用时 %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
