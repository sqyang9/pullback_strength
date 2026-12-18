# -*- coding: utf-8 -*-
"""
d60 — 60 分钟（hour）数据体检 / 定向补抓（2026-11-10，用户授权）

背景：kdata定时更新.cmd 已含 --freq day,week,hour，60min 数据本来就随一键更新；
但此前研究侧没有任何完整性校验，也没有「某只活跃股 hour 落后」的补救手段。
本脚本把 60min 变成和日线一样可核对、可补抓的一等数据：

  1. 用 parquet metadata 的 datetime 列 statistics 取每只股票 day/hour 的最后时间
     （不读数据体，5,559 只可在数秒内完成）。
  2. 分类：「活跃缺口」= day 到 CUT 但 hour 落后/缺文件；「历史停牌退市」= day 本身
     就落后于 CUT，不参与补抓、不算故障。
  3. 抽样精确检查最后一天是否 4 根 60min bar、有无重复 datetime。
  4. --fix 时只对活跃缺口调用 kdata 的 CLI 做定向增量补抓（--codes），再复检。
     不自己实现抓数逻辑，保证数据源、schema、落盘路径与 kdata 完全一致。

重要边界：
  - 现行信号口径（d50/d52/d57）只用日线，60min 不参与 Word；本脚本的失败/缺口
    只警告，绝不阻断 Word 生成。
  - 不修改 kdata定时更新.cmd、不加 --adjust hfq、不改 01_data、不改任何结论文件。
  - 唯一产出：00_fix/hour_check.json（体检报告，可被 d58 快照备份）。

退出码：0 = 齐备；3 = 仍有活跃缺口/抽样异常（警告，不阻断）；1 = 脚本错误。
"""
import os
import sys
import json
import time
import glob
import argparse
import collections
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d50_fix_price_base as d50  # noqa: E402  复用唯一股票池白名单

BASE = r'E:\00_programing\A股数据'
HOUR = os.path.join(BASE, 'kdata', 'parquet', 'hour', 'none')
DAY = os.path.join(BASE, 'kdata', 'parquet', 'day', 'none')
OUT = os.path.join(BASE, 'research', 'pullback_strength', '00_fix')
REPORT = os.path.join(OUT, 'hour_check.json')

KD_PY = r'C:\Users\003905\.workbuddy\binaries\python\envs\kdata\Scripts\python.exe'
KD_RUN = os.path.join(BASE, 'pipeline', 'run_kdata.py')

BARS_PER_DAY = 4          # 10:30 / 11:30 / 14:00 / 15:00
SAMPLE_DEFAULT = 120
MAX_FIX_DEFAULT = 200


def last_dt(path):
    """只取 parquet metadata 中 datetime 列的 max，不读数据体。"""
    try:
        pf = pq.ParquetFile(path)
        md = pf.metadata
        names = [md.schema.column(i).name for i in range(md.num_columns)]
        if 'datetime' not in names:
            return None
        idx = names.index('datetime')
        mx = None
        for r in range(md.num_row_groups):
            st = md.row_group(r).column(idx).statistics
            if st is None or not st.has_min_max or st.max is None:
                continue
            v = pd.Timestamp(st.max)
            if mx is None or v > mx:
                mx = v
        return mx
    except Exception:
        return None


def probe(item):
    mkt, sym, fp = item
    hp = os.path.join(HOUR, mkt, sym + '.parquet')
    dl = last_dt(fp)
    hl = last_dt(hp) if os.path.exists(hp) else None
    return dict(mkt=mkt, sym=sym,
                day_last=None if dl is None else str(dl)[:10],
                hour_last=None if hl is None else str(hl)[:10],
                hour_time=None if hl is None else str(hl)[:16],
                missing=not os.path.exists(hp))


def sample_check(row, n_days=5):
    """对单只股票精确核对最近 n_days 个交易日的 60min bar 数与重复。"""
    hp = os.path.join(HOUR, row['mkt'], row['sym'] + '.parquet')
    fp = os.path.join(DAY, row['mkt'], row['sym'] + '.parquet')
    try:
        h = pd.to_datetime(pd.read_parquet(hp, columns=['datetime'])['datetime'])
        d = pd.to_datetime(pd.read_parquet(fp, columns=['datetime'])['datetime'])
        days = sorted(set(d.dt.strftime('%Y-%m-%d')))[-n_days:]
        hd = h.dt.strftime('%Y-%m-%d')
        counts = {day: int((hd == day).sum()) for day in days}
        return dict(mkt=row['mkt'], sym=row['sym'],
                    last_bar=counts.get(days[-1], 0),
                    bad_days=sum(1 for v in counts.values() if v != BARS_PER_DAY),
                    dup=int(h.duplicated().sum()))
    except Exception as e:
        return dict(mkt=row['mkt'], sym=row['sym'], error=type(e).__name__)


def build_fix_cmd(gaps, workers=6):
    """构造 kdata 定向补抓命令（不执行，便于验收核对）。"""
    codes = ','.join(r['mkt'].lower() + r['sym'] for r in gaps)
    return [KD_PY, KD_RUN,
            '--codes', codes,
            '--freq', 'hour', '--adjust', 'none', '--source', 'sina',
            '--xcheck', 'none', '--workers', str(workers)]


def run_fix(gaps, timeout=600):
    cmd = build_fix_cmd(gaps)
    if not os.path.exists(KD_PY):
        return dict(ok=False, reason='kdata venv python not found', cmd=cmd)
    if not os.path.exists(KD_RUN):
        return dict(ok=False, reason='pipeline/run_kdata.py not found', cmd=cmd)
    try:
        p = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True,
                           encoding='utf-8', errors='replace', timeout=timeout)
        tail = (p.stdout or '').strip().splitlines()[-12:]
        return dict(ok=(p.returncode == 0), rc=p.returncode, cmd=cmd,
                    tail=tail, stderr=(p.stderr or '').strip()[-500:])
    except Exception as e:
        return dict(ok=False, reason='%s: %s' % (type(e).__name__, e), cmd=cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fix', action='store_true',
                    help='对活跃缺口调用 kdata CLI 定向补抓（默认只体检）')
    ap.add_argument('--max-fix', type=int, default=MAX_FIX_DEFAULT)
    ap.add_argument('--sample', type=int, default=SAMPLE_DEFAULT)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--no-report', action='store_true')
    a = ap.parse_args()
    t0 = time.time()

    fl = d50.file_list()
    print('=== 60min 数据体检 (d60) ===')
    print('研究股票池 %d 只 | hour 目录 %s' % (len(fl), HOUR))
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(probe, fl))

    day_counter = collections.Counter(r['day_last'] for r in rows if r['day_last'])
    cut = day_counter.most_common(1)[0][0] if day_counter else None
    print('CUT（日线众数最后日）= %s | 覆盖率 %.1f%%'
          % (cut, 100.0 * day_counter[cut] / len(rows)))

    ok, active_gap, history, err = [], [], [], []
    for r in rows:
        if r['day_last'] is None:
            err.append(r)
        elif r['day_last'] != cut:
            history.append(r)                    # day 本身就落后：停牌/退市，不算缺口
        elif r['hour_last'] == cut and not r['missing']:
            ok.append(r)
        else:
            active_gap.append(r)                 # day 到 CUT 但 hour 落后/缺文件
    print('hour 到 CUT：%d 只 | 活跃缺口：%d 只 | 日线末日不同：%d 只 | 读取异常：%d 只'
          % (len(ok), len(active_gap), len(history), len(err)))
    if active_gap[:8]:
        print('  活跃缺口样例：',
              [(r['mkt'], r['sym'], r['day_last'], r['hour_last']) for r in active_gap[:8]])

    # 抽样精确检查（只对已对齐的股票）
    sample = ok[::max(1, len(ok) // max(1, a.sample))][:a.sample] if ok else []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        sc = list(ex.map(sample_check, sample))
    bad_last = [s for s in sc if s.get('bad_days', 1) > 0]
    dup = [s for s in sc if s.get('dup', 0) > 0]
    print('抽样精确检查 %d 只：近五个交易日根数异常 %d 只 | 重复 datetime %d 只'
          % (len(sc), len(bad_last), len(dup)))

    fix = dict(attempted=False)
    if active_gap and a.fix:
        todo = active_gap[:a.max_fix]
        print('--fix：定向补抓 %d 只（上限 %d）…' % (len(todo), a.max_fix))
        fix = run_fix(todo)
        fix['attempted'] = True
        fix['n_codes'] = len(todo)
        print('  补抓结果：', 'OK' if fix.get('ok') else fix.get('reason', fix.get('rc')))
        if fix.get('tail'):
            for line in fix['tail'][-4:]:
                print('   ', line)
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            after = list(ex.map(probe, [(r['mkt'], r['sym'],
                                        os.path.join(DAY, r['mkt'], r['sym'] + '.parquet'))
                                       for r in todo]))
        fixed = sum(1 for r in after if r['hour_last'] == cut)
        fix['still_gap'] = len(todo) - fixed
        active_gap = [r for r in active_gap
                      if not any(x['sym'] == r['sym'] and x['mkt'] == r['mkt']
                                 and x['hour_last'] == cut for x in after)]
        print('  复检：补齐 %d 只 / 仍缺 %d 只' % (fixed, fix['still_gap']))
    elif active_gap:
        print('存在活跃缺口，但未指定 --fix（只体检）。加 --fix 可定向补抓。')

    verdict = 0 if (ok and not err and not active_gap and not bad_last and not dup) else 3
    rep = dict(ts=time.strftime('%Y-%m-%d %H:%M:%S'), cut=cut,
               pool=len(rows), hour_at_cut=len(ok) + (fixed if fix['attempted'] else 0),
               active_gap=len(active_gap), history_stale=len(history),
               read_error=len(err), day_coverage=round(day_counter[cut] / len(rows), 4),
               sample_n=len(sc), sample_bad_last=len(bad_last), sample_dup=len(dup),
               active_gap_codes=['%s/%s' % (r['mkt'], r['sym']) for r in active_gap[:100]],
               sample_bad_codes=[s for s in bad_last[:20]],
               fix=dict(attempted=fix.get('attempted'), n_codes=fix.get('n_codes'),
                        ok=fix.get('ok'), still_gap=fix.get('still_gap'),
                        reason=fix.get('reason')),
               verdict=verdict, elapsed=round(time.time() - t0, 1))
    if not a.no_report:
        os.makedirs(OUT, exist_ok=True)
        with open(REPORT, 'w', encoding='utf-8') as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)
        print('报告：%s' % REPORT)
    print('结论：%s（%.1fs）' % ('60min 数据齐备' if verdict == 0
                             else '仍有活跃缺口/抽样异常，见报告', time.time() - t0))
    return verdict


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as e:
        print('[ERROR] d60: %s: %s' % (type(e).__name__, e))
        raise SystemExit(1)
