# -*- coding: utf-8 -*-
"""
d57 — 每日一键：数据更新完毕后，自动生成「开盘前关注标的」Word

用法（在策略研究文件夹双击 run_daily_watch.cmd 即可）：
    python src/d57_daily_watch.py                     # 自动检测最新交易日 -> 下一工作日开盘前文档
    python src/d57_daily_watch.py --cut 2026-11-06   # 指定数据截止日
    python src/d57_daily_watch.py --as-of 2026-11-10 # 指定看盘日（覆盖自动推算）
    python src/d57_daily_watch.py --top 20           # Word 里列前 20 只（默认 12）
    python src/d57_daily_watch.py --all              # 列全部候选
    python src/d57_daily_watch.py --verify           # 与 00_fix/watchlist_1109.json 核对口径一致性
    python src/d57_daily_watch.py --check-only       # 只检测数据截止日，不生成文档

流程：
    1. 扫 kdata/parquet/day/none 全部日线，取「最后交易日众数」为 CUT，并报覆盖率
    2. 按 d50 的 watch 口径（严格首破 / 未跌回前高 / 7 条件）扫描最近 25 日候选
    3. 用 d55 struct_of + d56 classify_v2 给每个候选打两版前置结构标签（只读，不过滤）
    4. 调 d52.build_docx 生成四段图 + 7 条件清单 Word
    5. 产出到 00_fix/每日观察/<as_of>/，并复制一份到工作区 Claw 根目录

口径保证：第 2 步逐行复刻 d50.scan_one 的 watch 段；价格坐标直接调用 d50.load_raw /
build_adj；绘图与 OOXML 直接调用 d52。任何一处改口径必须同步改 d50/d52，并用 --verify 复核。
"""
import os
import sys
import io
import json
import glob
import time
import argparse
import shutil
import tempfile
from pathlib import Path
from watch_rules import observation_state, price_band
import datetime
import collections
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d50_fix_price_base as d50   # noqa: E402
import d55_pre_struct as d55       # noqa: E402
import d56_pre_struct_variants as d56  # noqa: E402
import d52_make_watch_docx as d52  # noqa: E402
import d78_multi_pattern_engine as d78  # noqa: E402

FIX = d50.OUT
DAILY = os.path.join(FIX, '每日观察')
CLAW = r'C:\Users\003905\WorkBuddy\Claw'
NAMES_FILE = os.path.join(FIX, 'names_cache.json')
OLD_WATCH = os.path.join(FIX, 'watchlist_1109.json')
SUMMARY = os.path.join(FIX, 'summary.json')

CONDS = ['pull', 'above', 'vol', 'tr', 'atr5', 'width', 'strict']


def last_date(arg):
    """只读 datetime 一列，返回该股票最后交易日。"""
    mkt, sym, fp = arg[:3]
    try:
        a = pd.read_parquet(fp, columns=['datetime'])
        if not len(a):
            return None
        dates = pd.to_datetime(a['datetime'])
        if len(arg) > 3:
            dates = dates[dates <= pd.Timestamp(arg[3]) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)]
        return dates.max().strftime('%Y-%m-%d') if len(dates) else None
    except Exception:
        return None


def detect_cut(workers=8, cutoff=None):
    fs = d50.file_list()
    dates = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for d in ex.map(last_date, [(*f,cutoff) for f in fs] if cutoff else fs, chunksize=40):
            if d:
                dates.append(d)
    if not dates:
        raise RuntimeError('没有读到任何日线文件，检查 kdata/parquet/day/none')
    cnt = collections.Counter(dates)
    cut, n = cnt.most_common(1)[0]
    coverage = n / len(dates)
    return dict(cut=cut, files=len(fs), dated=len(dates), coverage=round(coverage, 4),
                at_requested=cnt[cutoff or cut], latest=max(dates), top5=cnt.most_common(5))


def next_workday(cut):
    calendar = Path(d50.BASE)/'kdata'/'_calendar.json'
    if calendar.exists():
        sessions = json.loads(calendar.read_text(encoding='utf-8-sig'))['dates']
        following = [day for day in sessions if day > cut]
        if following:
            return min(following)
    # SSE announcement 2025/45, published 2025-12-22.
    closures = [('01-01','01-03'),('02-15','02-23'),('04-04','04-06'),('05-01','05-05'),
                ('06-19','06-21'),('09-25','09-27'),('10-01','10-07')]
    d = datetime.date.fromisoformat(cut)
    while True:
        d += datetime.timedelta(days=1)
        if d.year != 2026:
            raise ValueError('本地日历未覆盖下一交易日，请用 --as-of 指定看盘日')
        if d.weekday()<5 and not any(a <= d.strftime('%m-%d') <= b for a,b in closures):
            return d.isoformat()


def scan_watch_one(arg):
    """逐行复刻 d50.scan_one 的 watch 段；只扫最近 25 日首破候选，不算历史信号。"""
    mkt, sym, fp, cut = arg[:4]
    try:
        m = d50.load_raw(mkt, sym, fp, verified=True) if len(arg)>4 and arg[4] else d50.load_raw(mkt, sym, fp)
        if m is not None:
            m = m[m.d <= cut]
        if m is None or len(m) < d50.L + 30:
            return dict(rows=[], errors=[], updated=0)
        adj, _ = d50.build_adj(m)
        c, h, l, o, v = adj['c'], adj['h'], adj['l'], adj['o'], adj['v']
        d = m['d'].to_numpy()
        n = len(c)
        if not (np.all(np.isfinite(c)) and np.all(c > 0)):
            return dict(rows=[], errors=[], updated=0)
        if d[-1] != cut:
            return dict(rows=[], errors=[], updated=0)

        L, W = d50.L, d50.W
        rmax = pd.Series(h).rolling(L).max().to_numpy()
        prior_high = np.full(n, np.nan)
        prior_high[L:] = rmax[L - 1:-1]
        pc = c[:-1]
        tr = np.empty(n)
        tr[0] = h[0] - l[0]
        tr[1:] = np.maximum(h[1:] - l[1:],
                            np.maximum(np.abs(h[1:] - pc), np.abs(l[1:] - pc)))
        atr20 = pd.Series(tr).rolling(20).mean().to_numpy()
        atr5 = pd.Series(tr).rolling(5).mean().to_numpy()
        vol20 = pd.Series(v).rolling(20).mean().to_numpy()
        box_lo = pd.Series(l).rolling(L).min().to_numpy()

        rows, errors = [], []
        # 至少给 T1 留一根 K 线，避免 l[i+1:] 为空（与 d50 一致）
        for i in range(max(L + 2, n - 26), n - 1):
            P = prior_high[i]
            if not np.isfinite(P) or P <= 0 or c[i] <= P:
                continue
            if c[i - 1] > prior_high[i - 1]:
                continue                         # 非首破
            if l[i + 1:].min() < P:
                continue                         # 已破前高，结构作废
            j = n - 1
            E = c[j]
            width = (E - P) / E
            cond = dict(
                pull=bool(l[i + 1:j + 1].min() < c[i]),
                above=bool(E > P),
                vol=bool(vol20[j] > 0 and v[j] <= d50.VOLR * vol20[j]),
                tr=bool(atr20[j] > 0 and tr[j] <= d50.TRR * atr20[j]),
                atr5=bool(atr5[j] <= d50.ATR5R * atr20[j]),
                width=bool(d50.MINW <= width < d50.MAXW),
                strict=bool(E < c[i]))
            # 与 d50 一致：比率 NaN 时仍保留候选（cond 里对应项自然为 False），不额外剔除
            try:
                run, box, nlim, tag1 = d55.struct_of(adj, i)
                f = d56.features_of(adj, i)
                tag2 = d56.classify_v2(f)
            except Exception as e:
                errors.append('%s %s: struct %s' % (sym, d[i], type(e).__name__))
                run, box, nlim, tag1, tag2 = 0.0, 0.0, 0, '未知', '—'
            points = np.arange(i+1, j+1)
            widths = (c[points]-P)/c[points]
            valid = ((c[points] < c[i]) & (widths >= d50.MINW) & (widths < d50.MAXW)
                     & (v[points] <= d50.VOLR * vol20[points]) & (tr[points] <= d50.TRR * atr20[points])
                     & (vol20[points] > 0) & (atr20[points] > 0) & (atr5[points] <= d50.ATR5R * atr20[points]))
            daily_returns = c[i-L:j+1]/c[i-L-1:j]
            abnormal = (daily_returns < .72) | (daily_returns > 1.38)
            valid &= ~np.maximum.accumulate(abnormal)[points-(i-L)]
            confirmations = points[valid]
            rows.append(dict(first_confirmed=str(d[confirmations[0]]) if len(confirmations) else None,
                bad_window=bool(abnormal.any()),
                pivot_date=str(d[i-L+np.argmax(h[i-L:i])]),
                pullback_from_peak=float(E/max(h[i:j+1])-1),
                sym=sym, mkt=mkt, d0=str(d[i]), d1=str(d[j]),
                pivot=float(P), entry=float(E), close_t0=float(c[i]),
                width=float(width), days_wait=int(j - i),
                ok=bool(all(cond.values())), ncond=int(sum(1 for x in cond.values() if x)),
                cond=cond,
                vol_ratio=float(v[j] / vol20[j]) if vol20[j] > 0 else np.nan,
                tr_ratio=float(tr[j] / atr20[j]) if atr20[j] > 0 else np.nan,
                atr5_ratio=float(atr5[j] / atr20[j]) if atr20[j] > 0 else np.nan,
                box60=float((rmax[i - 1] - box_lo[i - 1]) / box_lo[i - 1])
                if np.isfinite(box_lo[i - 1]) and box_lo[i - 1] > 0 else np.nan,
                tag1=tag1, run60=round(float(run), 4), box_pre=round(float(box), 4),
                nlim=int(nlim), tag2=tag2,
                bars=[[str(d[t]), float(o[t]), float(h[t]),
                       float(l[t]), float(c[t]),
                       float(v[t])] for t in range(max(0, n - 90), n)]))
        return dict(rows=rows, errors=errors, updated=1)
    except Exception as e:
        return dict(rows=[], errors=['%s: %s: %s' % (sym, type(e).__name__, e)], updated=0)


def verify(all_rows, cut):
    """与基准（watch_1109.parquet 全部候选 / watchlist_1109.json 前 12）逐项核对，防止口径跑偏。"""
    if cut != '2026-11-06':
        return dict(skipped=True, reason='仅对 2026-11-06 基准做一致性核对')
    pq = os.path.join(FIX, 'watch_1109.parquet')
    old_all, source, old_total, old_confirmed = {}, 'none', 0, 0
    if os.path.exists(pq):
        wd = pd.read_parquet(pq)
        for _, r in wd.iterrows():
            old_all[str(r.sym) + '|' + str(r.d0)[:10]] = dict(
                pivot=float(r.pivot), entry=float(r.entry),
                close_t0=float(r.close_t0), width=float(r.width),
                ok=bool(r.ok), cond=json.loads(r['cond']))
        source, old_total, old_confirmed = 'watch_1109.parquet', len(wd), int(wd.ok.sum())
    elif os.path.exists(OLD_WATCH):
        old = json.load(io.open(OLD_WATCH, encoding='utf-8'))
        for x in old['list']:
            old_all[str(x['sym']) + '|' + x['d0'][:10]] = x
        source, old_total, old_confirmed = 'watchlist_1109.json', old['total'], old['confirmed']
    if not old_all:
        return dict(skipped=True, reason='找不到基准文件')
    keys = [str(x['sym'])+'|'+x['d0'][:10] for x in all_rows]
    present = set(keys)
    bad = [(k,'missing') for k in sorted(old_all.keys()-present)]
    bad += [(k,'unexpected') for k in sorted(present-old_all.keys())]
    bad += [(k,'duplicate') for k,n in collections.Counter(keys).items() if n>1]
    for x in all_rows:
        k = str(x['sym']) + '|' + x['d0'][:10]
        if k in old_all:
            y = old_all[k]
            for key in ['pivot', 'entry', 'close_t0', 'width']:
                if abs(float(x[key]) - float(y[key])) > 1e-6:
                    bad.append((k, key, x[key], y[key]))
            if x['cond'] != y['cond']:
                bad.append((k, 'cond', x['cond'], y['cond']))
            if bool(x['ok']) != bool(y['ok']):
                bad.append((k, 'ok', x['ok'], y['ok']))
    return dict(skipped=False, source=source, old_total=old_total, new_total=len(all_rows),
                old_confirmed=old_confirmed,
                new_confirmed=sum(1 for x in all_rows if x['ok']),
                compared=len(present & old_all.keys()), mismatches=bad[:20], mismatch_n=len(bad))


def main():
    ap = argparse.ArgumentParser(description='每日一键生成开盘前关注标的 Word')
    ap.add_argument('--cut', help='数据截止交易日 YYYY-MM-DD（默认自动检测）')
    ap.add_argument('--as-of', dest='as_of', help='看盘日 YYYY-MM-DD（默认 CUT 的下一工作日）')
    ap.add_argument('--top', type=int, default=12, help='Word 里列前 N 只候选，默认 12')
    ap.add_argument('--all', action='store_true', help='列出全部候选')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--output-dir', default=DAILY, help='盘前名单根目录')
    ap.add_argument('--no-copy', action='store_true', help='不复制到工作区 Claw 根目录')
    ap.add_argument('--check-only', action='store_true', help='只检测数据截止日')
    ap.add_argument('--verify', action='store_true', help='打印与 11/9 基准的口径一致性核对')
    ap.add_argument('--mode', choices=['multi', 'classic'], default='multi',
                    help='Word 候选模式：multi 多形态内涵版（默认）或 classic 经典版')
    a = ap.parse_args()

    t0 = time.time()
    info = detect_cut(a.workers, a.cut)
    cut = datetime.date.fromisoformat(a.cut).isoformat() if a.cut else info['cut']
    as_of = datetime.date.fromisoformat(a.as_of).isoformat() if a.as_of else next_workday(cut)
    print('数据检测：文件 %d / 有日期 %d / 众数 CUT %s / 覆盖率 %.1f%% / 最新 %s'
          % (info['files'], info['dated'], info['cut'], info['coverage'] * 100, info['latest']), flush=True)
    if info['coverage'] < .80:
        print('⚠ 覆盖率低于 80%%，可能有股票尚未更新到 %s；这些股票会被跳过。' % cut, flush=True)
    print('看盘日：%s（CUT 下一工作日，节假日请用 --as-of 指定）' % as_of, flush=True)
    if a.check_only:
        print(json.dumps(dict(info, as_of=as_of), ensure_ascii=False, indent=2))
        return

    fs = d50.file_list()
    if not a.cut and info['coverage'] < .80:
        raise RuntimeError('原始行情覆盖不足')
    if not a.cut:
        china = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
        today = china.date().isoformat()
        if as_of < today or (as_of == today and china.hour >= 15):
            raise RuntimeError(f'最新行情仍停在 {cut}，请先更新行情。历史回放请显式指定 --cut')
    if cut == d50.CUT:
        frozen = pd.read_parquet(os.path.join(FIX,'universe.parquet')).set_index('sym')['last']
        fs = [f for f in fs if frozen.get(f[1]) == cut]
    use_verified = cut > d50.CUT
    excluded = {}
    if use_verified:
        status = json.loads((Path(FIX)/'verified_hfq_status.json').read_text(encoding='utf-8'))
        if status['cut'] < cut or (not a.cut and status['cut'] != cut):
            raise RuntimeError('请先同步观察窗至行情截止日')
        excluded = status['excluded']
    args = [(mkt,sym,fp,cut,use_verified) for mkt,sym,fp in fs if sym not in excluded]
    rows, errors, universe = [], [], 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for k, res in enumerate(ex.map(scan_watch_one, args, chunksize=20), 1):
            rows.extend(res['rows'])
            errors.extend(res['errors'])
            universe += int(res.get('updated', 0))
            if k % 1000 == 0:
                print('  %d/%d 只，累计 %d 候选，%.0fs' % (k, len(args), len(rows), time.time() - t0),
                      flush=True)
    for row in rows:
        row['status'] = observation_state(row)
        row['price_band'] = price_band(row['pivot'], row['close_t0'])
        row['days_left'] = d50.W - row['days_wait']
    rows.sort(key=lambda x: (-int(x['status']=='当日首次确认'), -x['ncond'], x['width'], x['sym'], x['d0']))
    unique = {}
    for row in rows:
        if row['status'] in ('当日首次确认','等待确认'):
            unique.setdefault(row['sym'], row)
    confirmed = sum(x['status']=='当日首次确认' for x in unique.values())
    dated = info['at_requested']
    verify_result = verify(rows, cut)
    if (errors or dated == 0 or universe == 0 or universe < .80*dated or
            (not verify_result['skipped'] and verify_result['mismatch_n'])):
        raise RuntimeError(f'拒绝发布：有效 {universe}/{dated}，错误 {errors[:3]}，核对 {verify_result}')
    if as_of <= cut:
        raise ValueError('看盘日必须晚于数据截止日')
    print('扫描完成：有效股票 %d 只 / %d 条突破 / 首次确认 %d 只 / 错误 %d / %.0fs'
          % (universe, len(rows), confirmed, len(errors), time.time() - t0),
          flush=True)
    if errors[:3]:
        print('错误样例：', errors[:3], flush=True)

    os.makedirs(a.output_dir, exist_ok=True)
    final_dir = Path(a.output_dir)/as_of
    outdir = tempfile.mkdtemp(prefix='.build-'+as_of+'-', dir=a.output_dir)
    figdir = os.path.join(outdir, 'figs')
    os.makedirs(figdir, exist_ok=True)
    docx_path = os.path.join(outdir, '%s_关注标的.docx' % as_of)

    # 两版前置结构标签（只读，不筛候选）
    wps = {str(x['sym']) + '|' + x['d0'][:10]:
           dict(tag=x['tag1'], run=x['run60'], box=x['box_pre'], nlim=x['nlim']) for x in rows}
    v2 = {str(x['sym']) + '|' + x['d0'][:10]: dict(tag=x['tag2']) for x in rows}
    with open(os.path.join(outdir, 'watch_%s.json' % cut), 'w', encoding='utf-8') as f:
        json.dump(dict(as_of=as_of, cut=cut, total=len(rows),
                       confirmed=confirmed, symbol_count=len({x['sym'] for x in rows}), eligible=len(unique),
                       effective_universe=universe, denominator=dated, coverage=round(universe/dated,4), list=rows), f, ensure_ascii=False)
    with open(os.path.join(outdir, 'pre_struct.json'), 'w', encoding='utf-8') as f:
        json.dump(wps, f, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, 'pre_v2.json'), 'w', encoding='utf-8') as f:
        json.dump(v2, f, ensure_ascii=False, indent=2)

    names = d52.load_names()
    rows_for_doc = list(unique.values())
    if not a.all:
        rows_for_doc = rows_for_doc[:max(1, a.top)]

    multi_res = None
    reg_data = None
    if a.mode == 'multi':
        multi_res = d78.scan_market_watch(
            args, cut, use_verified=use_verified,
            top_n=max(1, a.top), all_flag=a.all, workers=a.workers)
        if multi_res['errors']:
            raise RuntimeError('多形态扫描异常：%s' % multi_res['errors'][:3])
        with open(os.path.join(outdir, 'patterns_%s.json' % cut), 'w', encoding='utf-8') as f:
            json.dump(dict(as_of=as_of, cut=cut, env=multi_res['env'],
                           sel=multi_res['sel'], pool=multi_res['pool']),
                      f, ensure_ascii=False)
        reg_file = os.path.join(FIX, 'multi_pattern_regression.json')
        if os.path.exists(reg_file):
            with open(reg_file, encoding='utf-8') as f:
                reg_data = json.load(f)
        sel = multi_res['sel']
        env = multi_res['env']
        pc = env['pat_counts']
        print('多形态精选：合格 %d 只（就绪 %d 只｜A:%d B:%d C:%d）→ Word 列示 %d 只｜市场宽度 %.1f%%（%s）'
              % (env['total_qualified'], env['ready_count'],
                 pc.get('A', 0), pc.get('B', 0), pc.get('C', 0),
                 len(sel), env['breadth_3d'], env['env_label']), flush=True)
    else:
        sel = [dict(x) for x in rows_for_doc]
        for x in sel:
            x['cond'] = dict(x['cond'])

    missing = sorted({str(x['sym']) for x in sel if str(x['sym']) not in names})
    if missing:
        with open(os.path.join(outdir, 'names_missing.json'), 'w', encoding='utf-8') as f:
            json.dump(missing, f, ensure_ascii=False, indent=2)
        print('简称缺失 %d 只（Word 里显示代码），清单：names_missing.json' % len(missing), flush=True)

    pointer = Path(FIX)/'history_current.txt'
    stats = json.loads((pointer.parent/pointer.read_text(encoding='utf-8').strip()/'summary.json').read_text(encoding='utf-8'))['strict']

    ctx = dict(as_of=as_of, cut=cut, total=len(rows),
               confirmed=confirmed, eligible=len(unique), symbols=len({x['sym'] for x in rows}),
               denominator=dated, stats=stats, strict_n=stats['n'], universe=universe,
               docx_path=docx_path, figdir=figdir,
               names=names, wps=wps, v2=v2,
               multi_mode=(a.mode == 'multi'),
               market_env=multi_res['env'] if multi_res else None,
               regression=reg_data)
    built = d52.build_docx(sel, ctx)
    print('Word：%s · %d bytes · %d entries · %d 图 · zip_ok=%s'
          % (str(final_dir/Path(docx_path).name), built['bytes'], built['entries'], built['images'], built['zip_ok']),
          flush=True)
    print('候选前 %d 只：' % len(sel),
          [(x[0], x[1], x[2], x[3], x[4], x[5]) for x in built['watchlist']], flush=True)

    if not built['zip_ok'] or built['images'] != len(sel):
        raise RuntimeError('Word 文件或图数验证失败')
    v = verify_result
    if a.verify:
        print('口径核对：', json.dumps(v, ensure_ascii=False)[:900], flush=True)

    with open(os.path.join(outdir, 'run.log'), 'w', encoding='utf-8') as f:
        f.write('as_of=%s\ncut=%s\ncoverage=%s\ntotal=%d\nconfirmed=%d\nerrors=%d\n'
                'docx=%s\nverify=%s\n' %
                (as_of, cut, round(universe/dated,4), len(rows),
                 confirmed, len(errors),
                 str(final_dir/Path(docx_path).name), json.dumps(v, ensure_ascii=False)[:400]))
    backup = Path(outdir+'.previous')
    if final_dir.exists():
        os.replace(final_dir, backup)
    try:
        os.replace(outdir, final_dir)
    except BaseException:
        if backup.exists() and not final_dir.exists():
            os.replace(backup, final_dir)
        raise
    if backup.exists():
        shutil.rmtree(backup)
    if not a.no_copy:
        src = final_dir/Path(docx_path).name
        with tempfile.NamedTemporaryFile(dir=CLAW, delete=False) as f:
            copy_path = f.name
        try:
            shutil.copy2(src, copy_path)
            os.replace(copy_path, Path(CLAW)/src.name)
        finally:
            Path(copy_path).unlink(missing_ok=True)
    print('完成，用时 %.0fs · 产出目录 %s' % (time.time() - t0, final_dir), flush=True)


if __name__ == '__main__':
    main()
