# -*- coding: utf-8 -*-
"""
d58 — 快照 / 过程审计 / 回滚（配合 A 根目录 WORK_RULES.md）

唯一工作目录 A 的重要文件 -> 只读归档 B/backups/<时间戳_主题>/
同时在 B/PROCESS_AUDIT.md 追加一条审计记录（追加式，永不覆盖）。

    python src/d58_snapshot.py --tag 基线 --note "改前状态"
    python src/d58_snapshot.py --tag 口径调整_改前 --note "..." --with-word
    python src/d58_snapshot.py --list
    python src/d58_snapshot.py --restore "<backups 里某次快照完整路径>" --yes
    python src/d58_snapshot.py --tag 测试 --dry-run

原则：B 只读；只有 --restore 能单向写回 A，且会自动先做一次 pre_restore 快照。
"""
import os
import sys
import glob
import json
import shutil
import hashlib
import argparse
import datetime

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

A = r'E:\00_programing\A股数据\research\pullback_strength'
B = r'E:\00_programing\A股回踩压缩策略研究_20261107'
BACKUPS = os.path.join(B, 'backups')
AUDIT = os.path.join(B, 'PROCESS_AUDIT.md')

GLOBS = [
    os.path.join(A, '*.md'),
    os.path.join(A, '*.cmd'),
    os.path.join(A, 'src', '*.py'),
    os.path.join(A, '00_fix', '*.md'),
    os.path.join(A, '00_fix', '*.json'),
    os.path.join(A, '00_fix', '*.jsonl'),   # d59 的 HFQ 同步日志（回滚依据）
    os.path.join(A, '00_fix', '*.parquet'),
    os.path.join(A, '00_fix', '*.log'),
]
WORD_GLOB = os.path.join(A, '00_fix', '每日观察', '*', '*_关注标的.docx')
SKIP = ('__pycache__', '/figs/', '每日观察')


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def collect(with_word=False):
    seen = {}
    for pat in GLOBS:
        for p in glob.glob(pat):
            if not os.path.isfile(p):
                continue
            rel = os.path.relpath(p, A).replace('\\', '/')
            if any(k in rel for k in SKIP):
                continue
            seen[rel] = p
    if with_word:
        ws = sorted(glob.glob(WORD_GLOB), key=os.path.getmtime, reverse=True)
        if ws:
            seen[os.path.relpath(ws[0], A).replace('\\', '/')] = ws[0]
    return sorted(seen.items())


def stamp():
    return datetime.datetime.now().strftime('%Y%m%d-%H%M')


def clean_tag(tag):
    return ''.join(c if (c.isalnum() or c in '_-') else '_' for c in tag)[:40]


def audit_append(text):
    os.makedirs(B, exist_ok=True)
    if not os.path.exists(AUDIT):
        with open(AUDIT, 'w', encoding='utf-8') as f:
            f.write('# 过程审计（追加式，永不覆盖）\n\n'
                    '> 记录格式：时间 / 触发类型 / 改动文件 / 理由 / 代价表 / '
                    '改前快照 / 改后快照 / 验收结果 / 确认人。\n> 规矩见 A\\WORK_RULES.md。\n\n')
    with open(AUDIT, 'a', encoding='utf-8') as f:
        f.write(text)


def unique_dest(base):
    d, i = base, 2
    while os.path.exists(d):
        d = '%s_%d' % (base, i)
        i += 1
    return d


def snapshot(tag, note, with_word=False, dry_run=False, kind='改前快照'):
    items = collect(with_word)
    total = sum(os.path.getsize(p) for _, p in items)
    print('待备份 %d 个文件 / %.2f MiB%s' %
          (len(items), total / 1048576, '（含最新 Word）' if with_word else ''))
    if dry_run:
        for rel, _ in items:
            print('  ', rel)
        return None
    dest = unique_dest(os.path.join(BACKUPS, '%s_%s' % (stamp(), clean_tag(tag))))
    files_dir = os.path.join(dest, 'files')
    os.makedirs(files_dir, exist_ok=True)
    recs = []
    for rel, p in items:
        out = os.path.join(files_dir, rel.replace('/', os.sep))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copy2(p, out)
        recs.append(dict(rel=rel, size=os.path.getsize(p), md5=md5(p)))
    manifest = dict(created=datetime.datetime.now().isoformat(timespec='seconds'),
                    tag=tag, note=note, kind=kind,
                    source_root=A, backup_root=B, rules='WORK_RULES.md',
                    n_files=len(recs), total_bytes=total, files=recs)
    with open(os.path.join(dest, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    audit_append(
        '## %s · %s\n'
        '- 触发类型：%s\n'
        '- 改动文件：无（本次只做快照）\n'
        '- 理由：%s\n'
        '- 代价表：—（快照本身不改变口径）\n'
        '- 改前快照：`%s`\n'
        '- 改后快照：待补\n'
        '- 验收结果：待补（重大修改后必须按 WORK_RULES.md §3 全绿）\n'
        '- 确认人：%s\n'
        '- 文件数 %d / 总字节 %d / manifest.json 含逐文件 md5\n\n'
        % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), tag or '手动快照',
           kind, note or '—', os.path.relpath(dest, B), '用户 2026-11-09 22:14 指示',
           len(recs), total))
    print('快照：%s' % dest)
    print('审计：%s（已追加一条）' % AUDIT)
    return dest


def list_snapshots():
    if not os.path.isdir(BACKUPS):
        print('尚无快照')
        return
    ms = sorted(glob.glob(os.path.join(BACKUPS, '*', 'manifest.json')))
    print('共 %d 份快照：' % len(ms))
    for m in ms:
        try:
            d = json.load(open(m, encoding='utf-8'))
            print('  %-46s %-22s %4d 文件  %7.2f MiB  %s' %
                  (os.path.basename(os.path.dirname(m)), d.get('created', '')[:16],
                   d.get('n_files', 0), d.get('total_bytes', 0) / 1048576,
                   d.get('note', '')[:40]))
        except Exception as e:
            print('  [损坏] %s : %s' % (m, e))


def restore(path, yes):
    path = os.path.abspath(path)
    if not path.startswith(os.path.abspath(BACKUPS) + os.sep):
        raise RuntimeError('拒绝：恢复源必须位于 %s 之下' % BACKUPS)
    mf = os.path.join(path, 'manifest.json')
    if not os.path.exists(mf):
        raise RuntimeError('找不到 manifest.json：%s' % mf)
    m = json.load(open(mf, encoding='utf-8'))
    if not yes:
        print('这是把 B 写回 A 的唯一合法方式。确认请加 --yes。')
        print('将恢复 %d 个文件，来源：%s' % (m['n_files'], path))
        return
    print('回滚前先做一次保护快照 …')
    snapshot('pre_restore', '自动：恢复 %s 之前的 A 状态' % os.path.basename(path),
             kind='回滚保护快照')
    ok, bad = 0, []
    for r in m['files']:
        src = os.path.join(path, 'files', r['rel'].replace('/', os.sep))
        dst = os.path.join(A, r['rel'].replace('/', os.sep))
        if not os.path.exists(src):
            bad.append((r['rel'], '快照内缺文件'))
            continue
        if not os.path.abspath(dst).startswith(os.path.abspath(A) + os.sep):
            bad.append((r['rel'], '路径越界'))
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        if md5(dst) != r['md5']:
            bad.append((r['rel'], '写回后 md5 不一致'))
        else:
            ok += 1
    audit_append(
        '## %s · 回滚 %s\n'
        '- 触发类型：回滚（B→A，已先做 pre_restore 保护快照）\n'
        '- 改动文件：%d 个（按 manifest 逐文件写回）\n'
        '- 理由：%s\n'
        '- 代价表：见对应改前/改后记录\n'
        '- 改前快照：`%s`\n'
        '- 改后快照：pre_restore_* 已自动生成\n'
        '- 验收结果：**待重跑 WORK_RULES.md §3 全部基线**（成功 %d / 异常 %d）\n'
        '- 确认人：执行 --restore --yes 的操作者\n\n'
        % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
           os.path.basename(path), ok, m.get('note', '—'),
           os.path.relpath(path, B), ok, len(bad)))
    print('回滚完成：成功 %d / 异常 %d' % (ok, len(bad)))
    for x in bad[:10]:
        print('  !', x)
    print('必须重跑 WORK_RULES.md §3 验收基线后才能继续开发。')


def main():
    ap = argparse.ArgumentParser(description='重大修改快照 / 过程审计 / 回滚')
    ap.add_argument('--tag', default='', help='快照主题，进入目录名')
    ap.add_argument('--note', default='', help='理由/改前状态说明')
    ap.add_argument('--with-word', action='store_true', help='额外备份最新一份每日 Word')
    ap.add_argument('--dry-run', action='store_true', help='只列文件，不写入 B')
    ap.add_argument('--list', action='store_true', help='列出已有快照')
    ap.add_argument('--restore', help='要恢复的快照目录完整路径')
    ap.add_argument('--yes', action='store_true', help='确认执行回滚')
    a = ap.parse_args()
    for p in (A, B):
        if not os.path.isdir(p):
            raise RuntimeError('目录不存在：%s' % p)
    if a.list:
        list_snapshots()
    elif a.restore:
        restore(a.restore, a.yes)
    else:
        snapshot(a.tag or '手动快照', a.note, a.with_word, a.dry_run)


if __name__ == '__main__':
    main()
