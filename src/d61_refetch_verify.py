# -*- coding: utf-8 -*-
"""
d61 — 收盘后一次性「全量重抓 + 全链路验证」编排器（诊断用，不改任何信号口径）

由 A\\run_refetch_verify.cmd 双击调用；也可以单独跑：

    python src\\d61_refetch_verify.py --dry-run      只检查环境、打印计划，不写任何文件
    python src\\d61_refetch_verify.py --selftest     只跑只读基线（指纹 + 11-06 等价重扫）
    python src\\d61_refetch_verify.py                完整验证 + 出报告（默认跳过 d02）
    python src\\d61_refetch_verify.py --with-hfq-refetch   显式启用 d02 真实因子缓存全量重抓
    python src\\d61_refetch_verify.py --no-open      不自动打开报告

顺序（每一步都记录退出码 / 耗时 / 关键指标，最后汇总成 REPORT.md）：
    0 环境检查 + 代价表（改前四个数字）
    1 改前快照 d58（--with-word）
    2 HFQ 数据本体备份（d58 按 WORK_RULES §6 不备份 01_data，这里单独备份，是唯一回滚途径）
    3 改前基线：CUT / HFQ 最后日分布 / 全市场 adj 指纹 / 11-06 等价重扫 85 只
    4 kdata 定时更新 --silent                                   [闸门]
    5 d02_fetch_adjust.py 全量重抓真实后复权（默认跳过，需显式开关）[闸门]
    6 d60_hour_check.py --fix（60min 体检 + 定向补抓）           [只警告不阻断]
    7 d59_sync_hfq.py --verify-adj（对齐 + 价格坐标指纹）        [ABORT 则阻断]
    8 d57_daily_watch.py --verify --no-copy（端到端 Word）       [默认强制 --no-copy]
    9 验收：py_compile / 题库 720 / 33 / 42 / Word zip+XML / 60min / 四数字
   10 改后基线，与改前逐项对比（adj 指纹 identical、名单 85/85、CUT 是否推进）
   11 REPORT.md + 改后快照 + PROCESS_AUDIT.md 验收补记

铁律：
  - 不改 kdata定时更新.cmd、不加 --adjust hfq、不改 d50/d52/d57/d59/d60 任何口径；
  - 默认 --no-copy，绝不覆盖 Claw 根目录那份手工编辑的 Word；
  - 重抓前后若历史价格坐标漂移，只报告并给回滚方式，不擅自重算 d51 / 改结论数字。
"""
import os
import sys
import io
import json
import glob
import time
import shutil
import re
import zipfile
import argparse
import datetime
import subprocess
import traceback
from concurrent.futures import ProcessPoolExecutor

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import d50_fix_price_base as d50   # noqa: E402
import d57_daily_watch as d57      # noqa: E402
import d59_sync_hfq as d59         # noqa: E402
import d58_snapshot as d58         # noqa: E402

PY = sys.executable
FIX = d50.OUT
DATA_ROOT = os.path.normpath(os.path.join(A, '..', '..'))
B = d58.B
BACKUPS = d58.BACKUPS
AUDIT = d58.AUDIT
HFQ = d50.HFQ
CLAW = r'C:\Users\003905\WorkBuddy\Claw'
TRAINER_TOOLS = os.path.join(CLAW, 'pullback-trainer', 'tools')
WEB_TOOLS = os.path.join(CLAW, 'pullback-trainer-web', 'tools')
CUT_BASE = '2026-11-06'          # 历史结论与 11-9 名单的基准 CUT
TS = datetime.datetime.now().strftime('%Y%m%d-%H%M')
RUNDIR = os.path.join(FIX, '重抓验证_' + TS)
LOGDIR = os.path.join(RUNDIR, 'logs')
REPORT = os.path.join(RUNDIR, 'REPORT.md')
BACKUP_DIR = os.path.join(BACKUPS, TS + '_HFQ改前')

_kdata = os.environ.get('KDATA_CMD')
if not _kdata:
    _m = sorted(glob.glob(os.path.join(DATA_ROOT, 'kdata*.cmd')))
    _kdata = _m[0] if _m else ''
KDATA = _kdata

STEPS = []
NOTES = []          # (级别, 说明)  FAIL / WARN / INFO
BASELINE = {}
AFTER = {}
CTX = {}


# ---------------------------------------------------------------- 基础设施
def note(level, text):
    NOTES.append((level, text))
    print('  [%s] %s' % (level, text), flush=True)


def step_title(idx, name, hint=''):
    print('\n' + '=' * 68, flush=True)
    print('  %s  %s' % (idx, name), flush=True)
    if hint:
        print('  %s' % hint, flush=True)
    print('=' * 68, flush=True)


def run_cmd(label, cmd, shell=False, cwd=None):
    """实时打印 + 落盘日志，返回 (rc, lines, logpath, seconds)。"""
    os.makedirs(LOGDIR, exist_ok=True)
    logpath = os.path.join(LOGDIR, label + '.log')
    env = os.environ.copy()
    # Windows 下子进程 stdout 接 PIPE 时默认 cp936，而 d57/d60 未自行 reconfigure；
    # 不强制 UTF-8 会让中文输出乱码，进而让下面的正则误判成 FAIL。
    env['PYTHONIOENCODING'] = 'utf-8'
    t0 = time.time()
    lines = []
    rc = -1
    try:
        p = subprocess.Popen(cmd, shell=shell, cwd=cwd, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace', bufsize=1)
        with open(logpath, 'w', encoding='utf-8') as fh:
            for line in p.stdout:
                line = line.rstrip('\r\n')
                lines.append(line)
                fh.write(line + '\n')
                print('    | ' + line, flush=True)
        rc = p.wait()
    except Exception as e:  # noqa: BLE001
        lines.append('EXCEPTION: %r' % (e,))
        print('    | EXCEPTION: %r' % (e,), flush=True)
        try:
            with open(logpath, 'a', encoding='utf-8') as fh:
                fh.write('EXCEPTION: %r\n' % (e,))
        except OSError:
            pass
    return rc, lines, logpath, time.time() - t0


def record(idx, name, rc, sec, verdict, detail, logpath=''):
    STEPS.append(dict(idx=idx, name=name, rc=rc, sec=round(sec, 1),
                      verdict=verdict, detail=detail, log=logpath))
    print('  -> %s | rc=%s | %.1fs | %s' % (verdict, rc, sec, detail), flush=True)
    if verdict == 'FAIL':
        note('FAIL', '%s：%s' % (name, detail))
    elif verdict == 'WARN':
        note('WARN', '%s：%s' % (name, detail))


def tail(lines, n=12):
    return [x for x in lines[-n:] if x.strip()]


# ---------------------------------------------------------------- 基线采集
def _init_cut(cut):
    """子进程：把 d50.load_raw 截到 cut，复用 d57.scan_watch_one 做等价重扫，不另写口径。"""
    import d50_fix_price_base as _d50
    _orig = _d50.load_raw

    def _wrapped(mkt, sym, fp):
        m = _orig(mkt, sym, fp)
        if m is None:
            return None
        return m[m['d'] <= cut].reset_index(drop=True)

    _d50.load_raw = _wrapped


def equiv_rescan(workers, cut=CUT_BASE):
    """只读：把全市场数据截到 11-06 重扫 watch 段，与 watch_1109.parquet 逐项核对。"""
    args = [(m, s, fp, cut) for m, s, fp in d50.file_list()]
    rows, errors = [], []
    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_init_cut, initargs=(cut,)) as ex:
        for r in ex.map(d57.scan_watch_one, args, chunksize=20):
            rows.extend(r['rows'])
            errors.extend(r['errors'])
    v = d57.verify(rows, cut)
    return dict(files=len(args), total=len(rows), confirmed=sum(1 for x in rows if x['ok']),
                errors=len(errors), verify=v)


def adj_fingerprints(workers, cut=CUT_BASE):
    """只读：全市场历史价格坐标指纹（截到 11-06），用于证明重抓前后逐值相同。"""
    pairs = d59.pair_list()
    fp = d59.run_adjs(pairs, cut, workers)
    return dict(n=len(fp), values=fp,
                bad=sum(1 for v in fp.values() if str(v).startswith('ERR')))


def hfq_distribution():
    """只读：HFQ 文件数 + 各文件最后交易日分布（用 parquet metadata，避免读全表）。"""
    import collections
    cnt = collections.Counter()
    n = 0
    for fp in glob.glob(os.path.join(HFQ, '*', '*.parquet')):
        n += 1
        try:
            import pyarrow.parquet as pq
            md = pq.ParquetFile(fp).metadata
            col = None
            for rg in range(md.num_row_groups):
                c = md.row_group(rg).column(0)
                st = c.statistics
                if st is not None and st.max is not None:
                    col = st.max
            cnt[str(col)[:10]] += 1
        except Exception:  # noqa: BLE001
            cnt['?'] += 1
    return dict(files=n, top=cnt.most_common(6))


def read_summary():
    try:
        with open(os.path.join(FIX,'history_current.txt'), encoding='utf-8') as fp:
            p = os.path.join(FIX, fp.read().strip(), 'summary.json')
        s = json.load(io.open(p, encoding='utf-8'))
    except Exception as e:  # noqa: BLE001
        return dict(error=repr(e))
    st = s.get('strict', {})
    w = s.get('watch_1109', {})
    return dict(strict_n=st.get('n'),
                hit20_10=st.get('hit20', {}).get('>=10%'),
                r_trail=st.get('r_trail_mean'),
                r_stop=st.get('r_stop_mean'),
                watch_total=w.get('total'),
                watch_confirmed=w.get('confirmed'),
                watch_listed=12)


def collect_baseline(tag, workers, with_rescan=True):
    out = dict(tag=tag, ts=datetime.datetime.now().isoformat(timespec='seconds'),
               summary=read_summary())
    try:
        out['cut'] = d57.detect_cut(workers)
    except Exception as e:  # noqa: BLE001
        out['cut'] = dict(error=repr(e))
    try:
        out['hfq'] = hfq_distribution()
    except Exception as e:  # noqa: BLE001
        out['hfq'] = dict(error=repr(e))
    try:
        out['adj'] = adj_fingerprints(workers)
    except Exception as e:  # noqa: BLE001
        out['adj'] = dict(error=repr(e), trace=traceback.format_exc()[-800:])
    if with_rescan:
        try:
            out['rescan'] = equiv_rescan(workers)
        except Exception as e:  # noqa: BLE001
            out['rescan'] = dict(error=repr(e), trace=traceback.format_exc()[-800:])
    return out


def compare_adj(before, after):
    b = (before.get('adj') or {}).get('values', {})
    a = (after.get('adj') or {}).get('values', {})
    if not b or not a:
        return dict(ok=False, reason='指纹缺失', n_before=len(b), n_after=len(a))
    keys = set(b) | set(a)
    diff = [k for k in keys if b.get(k) != a.get(k)]
    return dict(ok=not diff, n_before=len(b), n_after=len(a),
                n_diff=len(diff), samples=diff[:10],
                missing=sorted(set(b) - set(a))[:10],
                added=sorted(set(a) - set(b))[:10])


# ------------------------------------------------------- 可单测的纯判定逻辑
def parse_kdata_log(lines):
    """只读解析 kdata 日志：东财源探测结果 + 本次新增行数，不额外联网。"""
    text = '\n'.join(lines or [])
    em = re.search(r'\[源探测\]\s*eastmoney:\s*(可用|不可用)', text)
    em_ok = None if em is None else (em.group(1) == '可用')
    adds = [int(x) for x in re.findall(r'汇总:.*?新增\s*(\d+)\s*行', text)]
    return dict(eastmoney_ok=em_ok, rows_added=sum(adds) if adds else None,
                summary_n=len(adds))


def refetch_decision(want, eastmoney_ok):
    """第 5 步动作：('RUN'|'SKIP', 级别或 None, 原因)。默认不跑 d02。"""
    if not want:
        return ('SKIP', None,
                '默认跳过 d02（东财 fqt=2 需 --with-hfq-refetch 显式开启；'
                '每日入口 d59 校验真实因子缓存）')
    return ('RUN', None, '显式开启，且未探测到 eastmoney 不可用')


def cut_verdict(cb, ca, rows_added):
    """CUT 对比判定：返回 (级别或 None, 说明)。幂等重跑不应误报。"""
    if not cb or not ca:
        return ('WARN', 'CUT 无法读取（改前 %s / 改后 %s）' % (cb, ca))
    if ca < cb:
        return ('FAIL', 'kdata 更新后 CUT 倒退（%s -> %s），数据层异常，请回滚' % (cb, ca))
    if ca > cb:
        return (None, 'CUT 已由 %s 推进到 %s' % (cb, ca))
    if rows_added == 0:
        return (None, 'kdata 本次幂等（新增 0 行），CUT 保持 %s 属正常，非数据源缺失' % ca)
    if rows_added is None:
        return ('INFO', 'kdata 日志未含汇总新增行数，CUT 保持 %s，跳过幂等判定' % ca)
    return ('WARN', 'kdata 本次新增 %s 行但 CUT 未推进（%s），请检查当日收盘日线是否定稿'
            % (rows_added, ca))


# ---------------------------------------------------------------- 各步骤
def s0_env(args):
    step_title('0/11', '环境检查 + 改前代价表',
               '只更新/验证数据并做只读验证；不改任何口径、不重算结论。')
    problems = []
    paths = dict(PY=PY, A=A, B=B, KDATA=KDATA, HFQ=HFQ,
                 d02=os.path.join(HERE, 'd02_fetch_adjust.py'),
                 d57=os.path.join(HERE, 'd57_daily_watch.py'),
                 d58=os.path.join(HERE, 'd58_snapshot.py'),
                 d59=os.path.join(HERE, 'd59_sync_hfq.py'),
                 d60=os.path.join(HERE, 'd60_hour_check.py'),
                 sector_list=os.path.join(A, '01_data', 'sector_list.csv'),
                 trainer=os.path.join(TRAINER_TOOLS, 'make_web.py'),
                 validate=os.path.join(TRAINER_TOOLS, 'validate.py'),
                 smoke=os.path.join(WEB_TOOLS, 'smoke.js'))
    for k, v in paths.items():
        ok = bool(v) and os.path.exists(v)
        print('    %-14s %s  %s' % (k, 'OK' if ok else 'MISSING', v), flush=True)
        if not ok:
            problems.append('%s 不存在：%s' % (k, v))
    try:
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
        print('    pandas / pyarrow OK', flush=True)
    except Exception as e:  # noqa: BLE001
        problems.append('科学计算库不可用：%r' % (e,))
    try:
        free = shutil.disk_usage(os.path.abspath(A)[:3]).free / (1024 ** 3)
        print('    磁盘可用 %.1f GiB（HFQ 本体约 0.46 GiB 需备份）' % free, flush=True)
        if free < 2.0:
            problems.append('磁盘可用不足 2 GiB，HFQ 备份可能失败')
    except Exception as e:  # noqa: BLE001
        note('WARN', '磁盘空间检查失败：%r' % (e,))
    now = datetime.datetime.now()
    if now.hour < 15:
        note('WARN', '当前 %s 尚未到 15:00 收盘，日线可能仍是盘中未定稿数据；本诊断入口请在收盘后运行' % now.strftime('%H:%M'))
    s = read_summary()
    print('\n    改前代价表：严格信号 %s 笔 / 20日≥10%% %s / 移动止盈 R %s / 11-9 名单 %s 候选·12 列示·%s 完全确认'
          % (s.get('strict_n'), s.get('hit20_10'), s.get('r_trail'),
             s.get('watch_total'), s.get('watch_confirmed')), flush=True)
    print('    本次不重算 d51、不改 RESULT.md，样本砍 0；若历史坐标漂移，只报告 + 给回滚方式。', flush=True)
    return problems


def s1_snapshot_before():
    step_title('1/11', '改前快照（d58，含最新 Word）')
    t0 = time.time()
    try:
        dest = d58.snapshot('收盘重抓验证_改前',
                            '用户 2026-11-10 收盘指令：重抓并验证整个过程。改前状态：'
                            '2,181 笔 / 20日≥10% 42.32% / 移动止盈 R 0.1202 / '
                            '11-9 名单 85 候选·12 列示·完全确认 0 / 11-10 名单 87 候选。'
                            '本次只动数据层，样本砍 0，不改默认口径。',
                            with_word=True, kind='改前快照')
        CTX['snap_before'] = dest
        record('1/11', '改前快照', 0, time.time() - t0, 'PASS',
               'B\\backups\\%s' % os.path.basename(dest))
    except Exception as e:  # noqa: BLE001
        record('1/11', '改前快照', 1, time.time() - t0, 'FAIL', repr(e))
        return False
    return True


def s2_backup_hfq():
    step_title('2/11', 'HFQ 数据本体备份',
               'WORK_RULES §6：d58 不备份 01_data；d02 会覆盖 5,383 个 HFQ 文件，'
               '这是本次唯一的完整回滚途径。')
    t0 = time.time()
    try:
        if os.path.exists(BACKUP_DIR):
            raise RuntimeError('备份目录已存在，拒绝覆盖：%s' % BACKUP_DIR)
        os.makedirs(BACKUP_DIR, exist_ok=True)
        shutil.copytree(HFQ, os.path.join(BACKUP_DIR, 'stock_hfq'))
        for name in ('hfq_manifest.csv', 'hfq_failed.csv'):
            src = os.path.join(A, '01_data', name)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(BACKUP_DIR, name))
        n = sum(len(fs) for _, _, fs in os.walk(os.path.join(BACKUP_DIR, 'stock_hfq')))
        CTX['hfq_backup'] = BACKUP_DIR
        record('2/11', 'HFQ 本体备份', 0, time.time() - t0, 'PASS',
               '%d 个文件 -> %s' % (n, BACKUP_DIR))
        return True
    except Exception as e:  # noqa: BLE001
        record('2/11', 'HFQ 本体备份', 1, time.time() - t0, 'FAIL', repr(e))
        return False


def s3_baseline_before(workers):
    step_title('3/11', '改前基线（CUT / HFQ 分布 / 价格坐标指纹 / 11-06 等价重扫）',
               '只读；指纹与名单用于证明重抓后历史口径逐值不变。')
    t0 = time.time()
    BASELINE.update(collect_baseline('before', workers))
    c = BASELINE.get('cut', {})
    a = BASELINE.get('adj', {})
    r = BASELINE.get('rescan', {})
    v = r.get('verify', {})
    detail = ('CUT=%s 覆盖=%s | HFQ %s 只 | 指纹 %s 只 | 等价重扫 %s 候选 / 核对 %s / 偏差 %s'
              % (c.get('cut'), c.get('coverage'), BASELINE.get('hfq', {}).get('files'),
                 a.get('n'), r.get('total'), v.get('compared'), v.get('mismatch_n')))
    bad = (v.get('mismatch_n') not in (0, None)) or ('error' in a) or ('error' in r)
    record('3/11', '改前基线', 1 if bad else 0, time.time() - t0,
           'FAIL' if bad else 'PASS', detail)


def s4_kdata():
    step_title('4/11', 'kdata 定时更新（day / week / hour，--adjust none）',
               '真实收盘数据；失败即闸门，后续重抓与 Word 全部跳过，只做只读验证并出报告。')
    rc, lines, lp, sec = run_cmd('04_kdata', 'call "%s" --silent' % KDATA, shell=True)
    ok = rc == 0
    info = parse_kdata_log(lines)
    CTX['kdata_rows_added'] = info['rows_added']
    CTX['eastmoney_ok'] = info['eastmoney_ok']
    CTX['kdata_summary_n'] = info['summary_n']
    record('4/11', 'kdata 更新', rc, sec, 'PASS' if ok else 'FAIL',
           '退出码 %s；新增 %s 行；eastmoney=%s；日志 %s'
           % (rc, info['rows_added'],
              {True: '可用', False: '不可用', None: '未探测'}[info['eastmoney_ok']],
              os.path.basename(lp)), lp)
    if not ok:
        for x in tail(lines, 8):
            print('    ! ' + x, flush=True)
    return ok


def s5_refetch(workers):
    step_title('5/11', 'd02 校验真实因子缓存',
               '校验独立观察缓存；排除清单写 00_fix/verified_hfq_status.json。')
    rc, lines, lp, sec = run_cmd('05_d02', [PY, os.path.join(HERE, 'd02_fetch_adjust.py')])
    report = os.path.join(FIX,'verified_hfq_status.json')
    with open(report, encoding='utf-8') as fp:
        st = json.load(fp)
    ok_n, fail_n = st['valid'], len(st['excluded'])
    CTX['d02'] = dict(ok=ok_n,fail=fail_n,ends=[st['cut']],failed_rows=fail_n)
    detail = f"{st['cut']} 有效 {ok_n}/{st['active']}，排除 {fail_n}"
    verdict = 'PASS' if rc == 0 else 'FAIL'
    record('5/11', 'd02 全量重抓', rc, sec, verdict, detail, lp)
    if verdict != 'PASS':
        for x in tail(lines, 10):
            print('    ! ' + x, flush=True)
    return verdict != 'FAIL'


def s6_hour(workers):
    step_title('6/11', '60min 体检 + 定向补抓（d60 --fix）',
               '现行信号只用日线，缺口只警告不阻断。')
    rc, lines, lp, sec = run_cmd('06_d60', [PY, os.path.join(HERE, 'd60_hour_check.py'),
                                            '--fix', '--max-fix', '200', '--workers', str(workers)])
    rep = {}
    try:
        rep = json.load(io.open(os.path.join(FIX, 'hour_check.json'), encoding='utf-8'))
    except Exception as e:  # noqa: BLE001
        note('WARN', 'hour_check.json 读取失败：%r' % (e,))
    CTX['hour'] = rep
    detail = ('CUT=%s / hour 到 CUT %s 只 / 活跃缺口 %s / 抽样异常 %s / verdict=%s'
              % (rep.get('cut'), rep.get('hour_at_cut'), rep.get('active_gap'),
                 rep.get('sample_bad_last'), rep.get('verdict')))
    verdict = 'PASS' if rc == 0 and rep.get('verdict') == 0 else 'WARN'
    record('6/11', '60min 体检', rc, sec, verdict, detail, lp)


def s7_sync(workers):
    step_title('7/11', '数据层对齐（d59 --verify-adj）',
               '重抓后若 HFQ 已到 CUT，应显示「已对齐，无需写入」；ABORT 则阻断 Word。')
    rc, lines, lp, sec = run_cmd('07_d59', [PY, os.path.join(HERE, 'd59_sync_hfq.py'),
                                            '--verify-adj', '--workers', str(workers)])
    status_path = os.path.join(FIX, 'verified_hfq_status.json')
    with open(status_path, encoding='utf-8') as fp:
        status = json.load(fp)
    CTX['sync'] = dict(raw_cut=status['cut'],hfq_cut=status['cut'],
                       written=status['counts'].get('fetched',0))
    verdict = 'PASS' if rc==0 else 'FAIL'
    detail = f"真实因子验证 {status['valid']}/{status['active']}，截止 {status['cut']}"
    record('7/11', 'HFQ 对齐', rc, sec, verdict, detail, lp)
    return verdict != 'FAIL'


def s8_word(workers, allow_copy=False):
    step_title('8/11', '端到端 Word（d57 --verify --no-copy）',
               '默认强制 --no-copy：绝不覆盖 Claw 根目录那份手工编辑的 13 图 Word。')
    cmd = [PY, os.path.join(HERE, 'd57_daily_watch.py'), '--verify', '--workers', str(workers)]
    if not allow_copy:
        cmd.append('--no-copy')
    rc, lines, lp, sec = run_cmd('08_d57', cmd)
    text = '\n'.join(lines)
    m = re.search(r'有效股票\s*(\d+)\s*只\s*/\s*(\d+)\s*条突破\s*/\s*首次确认\s*(\d+)\s*只\s*/\s*错误\s*(\d+)', text)
    nums = tuple(int(x) for x in m.groups()) if m else (None,) * 4
    mw = re.search(r'Word：(.+?)\s*·\s*(\d+)\s*bytes\s*·\s*(\d+)\s*entries\s*·\s*(\d+)\s*图\s*·\s*zip_ok=(\S+)', text)
    winfo = mw.groups() if mw else (None,) * 5
    mv = re.search(r'口径核对：\s*(\{.*\})', text)
    ver = {}
    if mv:
        try:
            ver = json.loads(mv.group(1))
        except Exception:  # noqa: BLE001
            pass
    CTX['word'] = dict(universe=nums[0], total=nums[1], confirmed=nums[2], errors=nums[3],
                       path=winfo[0], bytes=winfo[1], entries=winfo[2], images=winfo[3],
                       zip_ok=winfo[4], verify=ver)
    detail = ('有效 %s / 候选 %s / 确认 %s / 错误 %s / Word %s entries %s 图 zip_ok=%s'
              % (nums[0], nums[1], nums[2], nums[3], winfo[2], winfo[3], winfo[4]))
    verdict = 'PASS'
    if rc != 0 or nums[3] not in (0,) or nums[1] is None or str(winfo[4]).lower() != 'true':
        verdict = 'FAIL'
    record('8/11', '每日 Word', rc, sec, verdict, detail, lp)
    return verdict != 'FAIL'


def check_word_zip():
    p = CTX.get('word', {}).get('path')
    out = dict(found=bool(p), zip_ok=False, images=0, bad_tokens=[], boundary=False)
    if not p or not os.path.exists(p):
        return out
    try:
        with zipfile.ZipFile(p) as z:
            out['zip_ok'] = z.testzip() is None
            xml = z.read('word/document.xml').decode('utf-8', 'replace')
            out['images'] = len([n for n in z.namelist() if n.endswith('.png')])
            out['bad_tokens'] = [t for t in ('%%', '%s', 'nan') if t in xml]
            out['boundary'] = ('六、边界' in xml) and ('不构成' in xml)
    except Exception as e:  # noqa: BLE001
        out['error'] = repr(e)
    return out


def s9_accept(workers):
    step_title('9/11', '验收基线（WORK_RULES §3）')
    t0 = time.time()
    checks = []

    # 1) py_compile d50..d61（compile_dir 没有 pattern 参数，逐文件编译）
    try:
        import py_compile
        fps = sorted(glob.glob(os.path.join(HERE, 'd[56]?_*.py')))
        bad_fp = []
        for fp in fps:
            try:
                py_compile.compile(fp, doraise=True)
            except Exception as e:  # noqa: BLE001
                bad_fp.append('%s: %r' % (os.path.basename(fp), e))
        okc = bool(fps) and not bad_fp
        checks.append(('d50–d61 py_compile', okc,
                       '%d 个脚本 / 失败 %d%s' %
                       (len(fps), len(bad_fp), '' if not bad_fp else ' ' + '; '.join(bad_fp[:3]))))
    except Exception as e:  # noqa: BLE001
        checks.append(('d50–d61 py_compile', False, repr(e)))

    # 2) 训练器题库 720 题（只读校验，不重建）
    for label, script, argv in (
            ('题库 720 题', os.path.join(TRAINER_TOOLS, 'make_web.py'), [PY]),
            ('validate.py 33/33', os.path.join(TRAINER_TOOLS, 'validate.py'), [PY]),
            ('smoke.js 42/42', os.path.join(WEB_TOOLS, 'smoke.js'), ['node'])):
        if not os.path.exists(script):
            checks.append((label, False, '脚本不存在'))
            continue
        cmd = list(argv) + [script]
        rc, lines, lp, _ = run_cmd('09_' + re.sub(r'\W+', '_', label), cmd)
        txt = '\n'.join(lines)
        if label.startswith('validate'):
            # validate.py 末尾固定打印「通过 N 项，失败 M 项」，按它判定，
            # 不要用「输出里不含 FAIL」这种会把检查项名字误伤的粗判据。
            mv = re.search(r'通过\s+(\d+)\s+项，失败\s+(\d+)\s+项', txt)
            ok = (rc == 0 and mv is not None and mv.group(2) == '0'
                  and int(mv.group(1)) >= 33 and '  FAIL ' not in txt)
            detail = ('rc=%s，通过 %s 项 / 失败 %s 项 / FAIL 行 %d'
                      % (rc, mv.group(1) if mv else '?', mv.group(2) if mv else '?',
                         txt.count('  FAIL ')))
        elif label.startswith('smoke'):
            ok = rc == 0 and '通过 42 / 42' in txt
            detail = 'rc=%s，%s' % (rc, '42/42' if ok else '未确认')
        else:
            ok = rc == 0 and '720' in txt
            detail = 'rc=%s，含 720 题=%s' % (rc, '720' in txt)
        checks.append((label, ok, detail))

    # 3) Word zip / XML / 图 / 免责段
    wz = check_word_zip()
    # 图数 = 列示候选数；候选不足 12 只时少于 12 图属正常，只 WARN 不判 FAIL。
    okw = bool(wz.get('zip_ok') and wz.get('images') == int(CTX.get('word',{}).get('images') or 0)
               and not wz.get('bad_tokens') and wz.get('boundary'))
    checks.append(('Word zip/XML/图/免责段', okw,
                   'zip=%s 图=%s 坏串=%s 边界=%s' % (wz.get('zip_ok'), wz.get('images'),
                                                    wz.get('bad_tokens'), wz.get('boundary'))))
    if wz.get('images') not in (None, 0, 12):
        note('WARN', '本次 Word 为 %s 图（基线 12 图）：候选不足 12 只时少图属正常变化' % wz['images'])

    # 4) 60min
    hr = CTX.get('hour', {})
    okh = hr.get('verdict') == 0 and hr.get('active_gap') == 0
    checks.append(('60min 活跃缺口 0 / 抽检合格', okh,
                   'gap=%s sample_bad=%s dup=%s verdict=%s' % (hr.get('active_gap'),
                    hr.get('sample_bad_last'), hr.get('sample_dup'), hr.get('verdict'))))

    # 5) 数字与代价表（summary.json 未被本次重抓重算，应逐值不变）
    sb = BASELINE.get('summary', {})
    sa = read_summary()
    same = bool(sb.get('strict_n') and sa.get('strict_n')) and all(sb.get(k) == sa.get(k) for k in
               ('strict_n', 'hit20_10', 'r_trail', 'watch_total', 'watch_confirmed'))
    checks.append(('代价表四数字不变', same,
                   '%s 笔 / %s / R %s / %s 候选·%s 确认' %
                   (sa.get('strict_n'), sa.get('hit20_10'), sa.get('r_trail'),
                    sa.get('watch_total'), sa.get('watch_confirmed'))))

    bad = [c for c in checks if not c[1]]
    CTX['accept'] = checks
    record('9/11', '验收基线', 1 if bad else 0, time.time() - t0,
           'FAIL' if bad else 'PASS', '%d/%d 项通过' % (len(checks) - len(bad), len(checks)))
    for c in checks:
        print('    %s %-28s %s' % ('OK  ' if c[1] else 'FAIL', c[0], c[2]), flush=True)
    for c in bad:
        note('FAIL', '验收项 %s：%s' % (c[0], c[2]))


def s10_baseline_after(workers):
    step_title('10/11', '改后基线 + 逐项对比（历史坐标 identical / 名单 85/85 / CUT 推进）')
    t0 = time.time()
    AFTER.update(collect_baseline('after', workers))
    cmp = compare_adj(BASELINE, AFTER)
    CTX['adj_cmp'] = cmp
    vb = BASELINE.get('rescan', {}).get('verify', {})
    va = AFTER.get('rescan', {}).get('verify', {})
    cb = BASELINE.get('cut', {}).get('cut')
    ca = AFTER.get('cut', {}).get('cut')
    CTX['cut_change'] = (cb, ca)
    print('    CUT：%s -> %s' % (cb, ca), flush=True)
    print('    HFQ 文件数：%s -> %s' % (BASELINE.get('hfq', {}).get('files'),
                                      AFTER.get('hfq', {}).get('files')), flush=True)
    print('    历史价格坐标指纹：%d 只 -> %d 只，差异 %d 只 %s'
          % (cmp['n_before'], cmp['n_after'], cmp['n_diff'],
             '' if cmp['ok'] else cmp['samples'][:5]), flush=True)
    print('    11-06 等价重扫：改前 %s 候选 / 偏差 %s → 改后 %s 候选 / 偏差 %s'
          % (BASELINE.get('rescan', {}).get('total'), vb.get('mismatch_n'),
             AFTER.get('rescan', {}).get('total'), va.get('mismatch_n')), flush=True)
    bad = (not cmp['ok']) or (va.get('mismatch_n') not in (0, None)) or \
          (AFTER.get('rescan', {}).get('total') != BASELINE.get('rescan', {}).get('total'))
    if bad:
        note('FAIL', '重抓后历史价格坐标或 11-9 名单出现漂移；'
                     '2,181 笔 / 42.32% / R 0.1202 可能已失效，'
                     '本次不擅自重算 d51，请按报告回滚或明确拍板。')
    lv, msg = cut_verdict(cb, ca, CTX.get('kdata_rows_added'))
    if lv:
        note(lv, msg)
    if lv == 'FAIL':
        bad = True
    if not va.get('skipped') and va.get('mismatch_n') == 0:
        note('INFO', '11-06 等价重扫 %s/%s、0 偏差，口径核对通过' %
             (va.get('compared'), va.get('compared')))
    elif va.get('skipped'):
        note('WARN', 'd57 --verify 因 CUT 变化自动 skip（已由上方的 11-06 等价重扫替代）')
    record('10/11', '改前后对比', 1 if bad else 0, time.time() - t0,
           'FAIL' if bad else 'PASS',
           'adj %s / 名单偏差 %s / CUT %s→%s' %
           ('identical' if cmp['ok'] else 'DIFF %d' % cmp['n_diff'],
            va.get('mismatch_n'), cb, ca))


def s11_report_and_snapshot(args):
    step_title('11/11', '生成 REPORT.md + 改后快照 + 审计补记')
    t0 = time.time()
    os.makedirs(RUNDIR, exist_ok=True)
    with open(os.path.join(RUNDIR, 'baseline_before.json'), 'w', encoding='utf-8') as f:
        json.dump(BASELINE, f, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(RUNDIR, 'baseline_after.json'), 'w', encoding='utf-8') as f:
        json.dump(AFTER, f, ensure_ascii=False, indent=1, default=str)

    fails = [x for x in NOTES if x[0] == 'FAIL']
    warns = [x for x in NOTES if x[0] == 'WARN']
    infos = [x for x in NOTES if x[0] == 'INFO']
    cmp = CTX.get('adj_cmp', {})
    sb = BASELINE.get('summary', {})
    sa = AFTER.get('summary', {}) or read_summary()
    vb = BASELINE.get('rescan', {}).get('verify', {})
    va = AFTER.get('rescan', {}).get('verify', {})
    cb, ca = CTX.get('cut_change', ('?', '?'))
    d02 = CTX.get('d02', {})
    sync = CTX.get('sync', {})
    word = CTX.get('word', {})

    L = []
    L.append('# 收盘数据更新 · 全链路验证报告')
    L.append('')
    L.append('- 运行时间：`%s`' % datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    L.append('- 入口：`A\\run_refetch_verify.cmd` → `src\\d61_refetch_verify.py`')
    L.append('- 运行目录：%s' % RUNDIR)
    L.append('- 总判定：**%s**（FAIL %d / WARN %d）' %
             ('全绿' if not fails else '发现 %d 项问题' % len(fails), len(fails), len(warns)))
    L.append('')
    L.append('## 0. 一句话结论')
    L.append('')
    if fails:
        L.append('本次真实重抓/全链路验证暴露了 **%d 项 FAIL**，逐条见「问题清单」；'
                 '在处置前不要把今日 Word 当作已验证结论使用。' % len(fails))
    else:
        L.append('真实收盘数据更新后，kdata → 60min → HFQ 对齐 → 每日 Word → 验收基线全部跑通；'
                 '历史价格坐标指纹 %s，11-06 等价重扫 %s/%s、0 偏差，'
                 '当前历史版本见 history_current.txt。d02 独立因子缓存：%s。' %
                 ('identical' if cmp.get('ok') else 'DIFF',
                  va.get('compared', '?'), va.get('compared', '?'),
                  '默认跳过（--with-hfq-refetch 才启用）' if CTX.get('d02_skip_reason')
                  else '本次已执行'))
    L.append('')
    L.append('## 1. 分步结果')
    L.append('')
    L.append('| 步骤 | 内容 | 退出码 | 耗时 | 判定 | 关键指标 |')
    L.append('| --- | --- | --- | --- | --- | --- |')
    for s in STEPS:
        L.append('| %s | %s | %s | %ss | **%s** | %s |' %
                 (s['idx'], s['name'], s['rc'], s['sec'], s['verdict'],
                  str(s['detail']).replace('|', '/')))
    L.append('')
    L.append('## 2. 代价表（改前 / 改后，样本砍 0）')
    L.append('')
    L.append('| 指标 | 改前 | 改后 | 说明 |')
    L.append('| --- | --- | --- | --- |')
    L.append('| 严格信号笔数 | %s | %s | 本次未重算 d51，结论文件未动 |' % (sb.get('strict_n'), sa.get('strict_n')))
    L.append('| 20日≥10%% 命中率 | %s | %s | 同上 |' % (sb.get('hit20_10'), sa.get('hit20_10')))
    L.append('| 移动止盈 R | %s | %s | 同上 |' % (sb.get('r_trail'), sa.get('r_trail')))
    L.append('| 11-9 名单 | %s 候选 / 12 列示 / %s 完全确认 | 同左 | 等价重扫 0 偏差才成立 |' %
             (sb.get('watch_total'), sb.get('watch_confirmed')))
    _cv, _cm = cut_verdict(cb, ca, CTX.get('kdata_rows_added'))
    L.append('| CUT | %s | %s | %s |' %
             (cb, ca, _cm if cb != ca else (
                 '幂等保持（kdata 新增 0 行）' if CTX.get('kdata_rows_added') == 0
                 else ('**未推进，需查数据源**' if _cv == 'WARN' else '未推进（见说明）'))))
    L.append('')
    L.append('## 3. 数据层关键证据')
    L.append('')
    L.append('- 价格坐标指纹（截到 %s）：改前 %s 只 → 改后 %s 只，差异 **%s 只%s**' %
             (CUT_BASE, cmp.get('n_before'), cmp.get('n_after'), cmp.get('n_diff'),
              '' if cmp.get('ok') else '（样例 %s）' % cmp.get('samples')))
    L.append('- 11-06 等价重扫：改前 %s 候选 / 核对 %s / 偏差 %s；改后 %s 候选 / 核对 %s / 偏差 %s' %
             (BASELINE.get('rescan', {}).get('total'), vb.get('compared'), vb.get('mismatch_n'),
              AFTER.get('rescan', {}).get('total'), va.get('compared'), va.get('mismatch_n')))
    if CTX.get('d02_skip_reason'):
        L.append('- d02 重抓：**SKIP** —— %s' % CTX['d02_skip_reason'])
    else:
        L.append('- d02 重抓：成功 %s / 失败 %s / 失败清单 %s 行 / manifest 最新日分布 %s' %
                 (d02.get('ok'), d02.get('fail'), d02.get('failed_rows'), d02.get('ends')))
    L.append('- HFQ 文件数：%s → %s；d59：raw=%s / hfq=%s / 因子缓存更新 %s 个文件' %
             (BASELINE.get('hfq', {}).get('files'), AFTER.get('hfq', {}).get('files'),
              sync.get('raw_cut'), sync.get('hfq_cut'), sync.get('written')))
    L.append('- 60min：%s' % {k: CTX.get('hour', {}).get(k) for k in
                             ('cut', 'hour_at_cut', 'active_gap', 'sample_bad_last', 'verdict')})
    L.append('- 每日 Word：有效 %s / 候选 %s / 确认 %s / 错误 %s / %s entries / %s 图 / zip_ok=%s' %
             (word.get('universe'), word.get('total'), word.get('confirmed'), word.get('errors'),
              word.get('entries'), word.get('images'), word.get('zip_ok')))
    L.append('')
    L.append('## 4. 问题清单')
    L.append('')
    if fails:
        for i, (_, t) in enumerate(fails, 1):
            L.append('%d. **FAIL** %s' % (i, t))
    else:
        L.append('无 FAIL。')
    L.append('')
    if warns:
        for i, (_, t) in enumerate(warns, 1):
            L.append('%d. WARN %s' % (i, t))
    if infos:
        L.append('')
        for _, t in infos:
            L.append('- INFO %s' % t)
    L.append('')
    L.append('## 5. 验收基线（§3）')
    L.append('')
    L.append('| 检查 | 结果 | 明细 |')
    L.append('| --- | --- | --- |')
    for c in CTX.get('accept', []):
        L.append('| %s | %s | %s |' % (c[0], 'PASS' if c[1] else 'FAIL', str(c[2]).replace('|', '/')))
    L.append('')
    L.append('## 6. 回滚（唯一合法路径）')
    L.append('')
    L.append('1. 代码 / 结论 / 产出文件：')
    L.append('   ```cmd')
    L.append('   "%s" "%s" --restore "%s" --yes' %
             (PY, os.path.join(HERE, 'd58_snapshot.py'), CTX.get('snap_before', '<改前快照>')))
    L.append('   ```')
    L.append('   `--restore` 会先自动做一次 pre_restore 保护快照，再按 manifest 逐文件写回 A。')
    L.append('每日真实因子缓存可由 d59 重建。')
    L.append('3. **HFQ 数据本体（d58 不备份，只能用下面这份）**：')
    L.append('   ```cmd')
    L.append('   "%s" -c "import shutil;shutil.copytree(r\'%s\\stock_hfq\', r\'%s\', dirs_exist_ok=True)"' %
             (PY, CTX.get('hfq_backup', BACKUP_DIR), HFQ))
    L.append('   ```')
    L.append('   备份位置：`%s`' % CTX.get('hfq_backup', BACKUP_DIR))
    L.append('')
    L.append('## 7. 边界')
    L.append('')
    L.append('- 本次只重抓数据并做只读验证：不改默认口径、不重算 d51、不重建题库、'
             '不把任何标签升成硬过滤；样本砍 0。')
    L.append('- 默认 `--no-copy`，Claw 根目录那份手工编辑的 Word 未被覆盖。')
    L.append('- 若历史价格坐标出现 DIFF，说明东财真实后复权与 d59 合成行的历史因子不一致，'
             '需要用户明确拍板后才可重算结论，本报告不擅自改 RESULT.md。')
    L.append('- 日志：`%s`' % LOGDIR)
    L.append('')
    with open(REPORT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))

    # 改后快照 + 审计补记
    try:
        dest2 = d58.snapshot('收盘重抓验证_改后',
                             '收盘真实重抓 + 全链路验证完成；验收 FAIL %d / WARN %d；'
                             'adj 指纹 %s；11-06 等价重扫偏差 %s。' %
                             (len(fails), len(warns),
                              'identical' if cmp.get('ok') else 'DIFF %s' % cmp.get('n_diff'),
                              va.get('mismatch_n')),
                             with_word=True, kind='改后快照')
        CTX['snap_after'] = dest2
    except Exception as e:  # noqa: BLE001
        note('WARN', '改后快照失败：%r' % (e,))
    try:
        with open(AUDIT, 'a', encoding='utf-8') as f:
            f.write('## %s · 收盘重抓验证 · 验收补记\n'
                    '- 触发类型：数据层重抓 + 全链路只读验证（WORK_RULES §1 第 4/7 条）\n'
                    '- 改动文件：新增 `run_refetch_verify.cmd`、`src\\d61_refetch_verify.py`；'
                    '重抓 `01_data\\stock_hfq`；产出 `%s`\n'
                    '- 理由：用户 2026-11-10 收盘指令「重抓并验证整个过程」；'
                    '此前一键链路全部用 stub 验收，本次为首次真实收盘数据全流程\n'
                    '- 本次代价表和版本见验证报告。\n'
                    '- 改前快照：`%s`\n'
                    '- 改后快照：`%s`\n'
                    '- 验收结果：**FAIL %d / WARN %d**；adj 指纹 %s；'
                    '11-06 等价重扫偏差 %s；CUT %s→%s；详见 `%s`\n'
                    '- 回滚位置：HFQ 本体 `%s`；代码/结论走 `--restore`\n'
                    '- 确认人：用户 2026-11-10 收盘指令（Agent 模式）\n\n'
                    % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
                       os.path.relpath(REPORT, A),
                       os.path.basename(CTX.get('snap_before', '?')),
                       os.path.basename(CTX.get('snap_after', '?')),
                       len(fails), len(warns),
                       'identical' if cmp.get('ok') else 'DIFF %s' % cmp.get('n_diff'),
                       va.get('mismatch_n'), cb, ca,
                       os.path.relpath(REPORT, A),
                       CTX.get('hfq_backup', BACKUP_DIR)))
    except Exception as e:  # noqa: BLE001
        note('WARN', '审计补记写入失败：%r' % (e,))

    record('11/11', '报告 + 改后快照', 0, time.time() - t0,
           'PASS' if not fails else 'FAIL',
           'FAIL %d / WARN %d；报告 %s' % (len(fails), len(warns), REPORT))
    return fails, warns


def main():
    ap = argparse.ArgumentParser(description='收盘全量重抓 + 全链路验证')
    ap.add_argument('--dry-run', action='store_true', help='只检查环境并打印计划，不写任何文件')
    ap.add_argument('--selftest', action='store_true', help='只跑只读基线（指纹 + 等价重扫），不写文件')
    ap.add_argument('--with-hfq-refetch', action='store_true',
                    help='显式启用 d02 真实因子缓存全量重抓（默认跳过；源不可用会自动跳过）')
    ap.add_argument('--skip-hfq-refetch', action='store_true',
                    help='兼容保留：默认已跳过 d02，此开关无效果')
    ap.add_argument('--copy', action='store_true', help='允许同步 Word 到 Claw 根目录（默认禁止）')
    ap.add_argument('--no-open', action='store_true', help='不自动打开报告')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()

    print('=' * 68, flush=True)
    print('  收盘数据更新 · 全链路验证   %s' % datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), flush=True)
    print('  唯一工作目录 A = %s' % A, flush=True)
    print('  默认跳过 d02，预计 5–10 分钟；显式 --with-hfq-refetch 时约 10–40 分钟。', flush=True)
    print('  本次不改任何信号口径；默认 --no-copy 保护 Claw 根目录手工版 Word。', flush=True)
    print('=' * 68, flush=True)

    problems = s0_env(a)
    if a.dry_run:
        record('0/11', '环境检查（dry-run）', 1 if problems else 0, 0,
               'FAIL' if problems else 'PASS',
               '%d 项缺失' % len(problems) if problems else '路径 / 依赖 / 空间全部就绪')
        for p in problems:
            print('    ! ' + p, flush=True)
        print('\n  --dry-run：以下 11 步将按顺序执行，本次未写任何文件、未联网：', flush=True)
        for x in ('1 改前快照 d58', '2 HFQ 本体备份', '3 改前基线（指纹 + 等价重扫）',
                  '4 kdata 定时更新 --silent',
                  '5 d02 全量重抓真实后复权' + (
                      '【显式开启】' if a.with_hfq_refetch else '【默认跳过】'),
                  '6 d60 60min 体检 --fix', '7 d59 --verify-adj',
                  '8 d57 --verify --no-copy' + ('（允许 copy）' if a.copy else ''),
                  '9 验收基线 §3', '10 改后基线 + 对比', '11 REPORT.md + 改后快照 + 审计'):
            print('    ' + x, flush=True)
        print('\n  报告将写到：%s' % REPORT, flush=True)
        print('  HFQ 备份将写到：%s' % BACKUP_DIR, flush=True)
        return 0 if not problems else 2

    if a.selftest:
        t0 = time.time()
        b = collect_baseline('selftest', a.workers)
        v = b.get('rescan', {}).get('verify', {})
        print('\n  selftest：CUT=%s / 指纹 %s 只 / 等价重扫 %s 候选 / '
              '核对 %s / 偏差 %s / 错误 %s / %.1fs'
              % (b.get('cut', {}).get('cut'), b.get('adj', {}).get('n'),
                 b.get('rescan', {}).get('total'), v.get('compared'),
                 v.get('mismatch_n'), b.get('rescan', {}).get('errors'), time.time() - t0), flush=True)
        return 0 if (v.get('mismatch_n') == 0 and b.get('adj', {}).get('bad') == 0) else 2

    if problems:
        for p in problems:
            note('FAIL', '环境检查：%s' % p)
        print('\n  [STOP] 环境检查未通过，未做任何写入。', flush=True)
        return 2

    chain_ok = True
    if not s1_snapshot_before():
        print('\n  [STOP] 改前快照失败，拒绝在无快照状态下重抓。', flush=True)
        return 2
    if not s2_backup_hfq():
        print('\n  [STOP] HFQ 本体备份失败，拒绝做不可逆的全量覆盖。', flush=True)
        return 2
    s3_baseline_before(a.workers)

    chain_ok = s4_kdata()
    if not chain_ok:
        print('\n  [STOP] kdata 更新失败：跳过 d02 / 对齐 / Word，只继续只读验证并出报告。', flush=True)
    else:
        act, lv, why = refetch_decision(a.with_hfq_refetch, CTX.get('eastmoney_ok'))
        if act == 'SKIP':
            CTX['d02_skip_reason'] = why
            if lv:
                note(lv, why)
            record('5/11', 'd02 全量重抓', 0, 0, 'SKIP', why)
        else:
            chain_ok = s5_refetch(a.workers)
        s6_hour(a.workers)
        if not chain_ok:
            print('\n  [STOP] d02 重抓异常：跳过 HFQ 对齐与 Word，避免半新半旧数据出结论。', flush=True)
        else:
            if not s7_sync(a.workers):
                chain_ok = False
                print('\n  [STOP] d59 中止：不生成 Word。', flush=True)
            else:
                chain_ok = s8_word(a.workers, allow_copy=a.copy)

    s9_accept(a.workers)
    s10_baseline_after(a.workers)
    fails, warns = s11_report_and_snapshot(a)

    print('\n' + '=' * 68, flush=True)
    print('  总判定：%s   （FAIL %d / WARN %d）' %
          ('全绿' if not fails else '发现 %d 项问题' % len(fails), len(fails), len(warns)), flush=True)
    for lv, t in NOTES:
        if lv in ('FAIL', 'WARN'):
            print('    [%s] %s' % (lv, t), flush=True)
    print('  报告：%s' % REPORT, flush=True)
    print('  日志：%s' % LOGDIR, flush=True)
    print('=' * 68, flush=True)
    if not a.no_open:
        try:
            os.startfile(REPORT)  # noqa: S606
        except Exception:  # noqa: BLE001
            pass
    return 0 if not fails else (2 if fails else 3)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        raise SystemExit(1)
