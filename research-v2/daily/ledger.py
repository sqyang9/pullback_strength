#!/usr/bin/env python3
"""三本账记录层（audit_docx_response.md 第六节落地）。

只做记录，不改任何信号定义/去重顺序，不被生产定时任务调用（接线需
endu 确认，见 ../ledger_README.md）。

三本账：
  1. 原始信号账本 quiz/raw_signal_ledger.csv —— T 日收盘满足最终定义的
     信号永久入账，append-only，永不删改。trough 在 T 日即入账，
     不等 T+1（次日跳空剔除只影响可执行账本，不回改原始账本）。
  2. 可执行账本 quiz/executable_ledger.csv —— T+1 起逐笔追加状态行：
     可执行 / 放弃（开盘<=失效位）/ 未成交（一字涨停）/
     等待（停牌，顺延再判）/ 取消（停牌等待超 5 日）。
     只追加，不回改原始账本；终局状态（可执行/放弃/未成交/取消）
     写入后同一信号不再接受新状态行。
  3. 主观账本 quiz/subjective_trades.csv —— 已有，本模块不碰。
  现有 quiz/forward_record.csv 保持原样，本模块不碰。

幂等：原始账本以 (signal_date, code, pattern) 为唯一键，重复入账
跳过并在返回值里报告；可执行账本以
(signal_date, code, pattern, check_date, status) 去重。

接口面向 daily_scan.py 的 scan_result.json 结构设计：
  extract_new_signals(res) 取 cut 当日新确认三形态名单并归一化；
  append_raw(...) 入原始账；pending_executable() 列出待判 T+1 的信号；
  append_executable(...) 写状态行；replay_check(a, b) 逐日回放比对。
"""
import csv
import hashlib
import os
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
QUIZ = os.path.join(BASE, "quiz")
SIGNALS_PY = os.path.join(HERE, "signals.py")
RAW_LEDGER = os.path.join(QUIZ, "raw_signal_ledger.csv")
EXEC_LEDGER = os.path.join(QUIZ, "executable_ledger.csv")

RAW_FIELDS = ["signal_date", "code", "sym", "name", "pattern",
              "confirm_price", "invalid_price", "recorded_at",
              "definition_hash"]
EXEC_FIELDS = ["signal_date", "code", "sym", "name", "pattern",
               "check_date", "status", "open_price", "invalid_price",
               "reason", "recorded_at", "definition_hash"]

TERMINAL_STATUSES = {"可执行", "放弃", "未成交", "取消"}
ALL_STATUSES = TERMINAL_STATUSES | {"等待"}
MAX_WAIT_DAYS = 5  # 停牌等待超 5 日取消（audit 第六节）

_PATTERN_ALIASES = {
    "platform": "平台", "平台": "平台", "平台均衡": "平台",
    "vcp": "VCP", "VCP": "VCP", "VCP严格": "VCP",
    "trough": "trough", "trough长底部": "trough",
}
# scan_result.json 三名单的字段映射：(确认价字段, 失效位字段)
_SCAN_FIELDS = {
    "平台": ("E", "P"),        # 确认价 E，失效位 pivot P
    "trough": ("close", "stop"),  # 确认价收盘，失效位 20 日低点 stop
    "VCP": ("close", "stop"),     # 确认价收盘，失效位收缩低点 stop
}
_SCAN_KEYS = {"platform_sig": "平台", "trough_sig": "trough",
              "vcp_sig": "VCP"}

_CST = timezone(timedelta(hours=8))


def definition_hash(signals_path=None):
    """冻结定义的版本指纹：signals.py 文件内容的 sha256（全长 hex）。"""
    path = signals_path or SIGNALS_PY
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _now_cst():
    return datetime.now(_CST).isoformat(timespec="seconds")


def _norm_pattern(pattern):
    p = _PATTERN_ALIASES.get(str(pattern).strip())
    if p is None:
        raise ValueError(f"未知形态: {pattern!r}（应为 平台/VCP/trough）")
    return p


def _split_sym(row):
    """从 sym（sh600826）或 code（600826）得到 (code, sym)。"""
    sym = str(row.get("sym") or "").strip()
    code = str(row.get("code") or "").strip()
    if sym and not code:
        code = sym[2:] if sym[:2] in ("sh", "sz", "bj") else sym
    if code:
        code = code.zfill(6)
    if not sym and code:
        sym = code  # 前缀未知时 sym 退化为 code，不编造交易所前缀
    if not code:
        raise ValueError(f"信号缺代码: {row!r}")
    return code, sym


def normalize_signal(row, pattern=None):
    """把一条信号归一化为原始账本行（不含 recorded_at/definition_hash）。

    接受两种输入：
      a) scan_result.json 名单行（须给 pattern，或行内带 pattern 字段）：
         平台 {sym,date,name,E,P} / trough {sym,date,name,close,stop}
         / VCP {sym,date,name,close,pivot,stop}
      b) 已归一化行 {signal_date,code,name,pattern,confirm_price,
         invalid_price}
    """
    row = dict(row)
    pattern = _norm_pattern(pattern or row.get("pattern") or "")
    code, sym = _split_sym(row)
    signal_date = str(row.get("signal_date") or row.get("date") or "")[:10]
    if len(signal_date) != 10:
        raise ValueError(f"信号缺 signal_date/date: {row!r}")
    if "confirm_price" in row and "invalid_price" in row:
        confirm, invalid = row["confirm_price"], row["invalid_price"]
    else:
        cf, invf = _SCAN_FIELDS[pattern]
        if cf not in row or invf not in row:
            raise ValueError(
                f"{pattern} 信号缺 {cf}/{invf} 字段: {sorted(row)}")
        confirm, invalid = row[cf], row[invf]
    confirm, invalid = float(confirm), float(invalid)
    if not (confirm > 0 and invalid > 0):
        raise ValueError(f"价格非正: confirm={confirm} invalid={invalid}")
    return dict(signal_date=signal_date, code=code, sym=sym,
                name=str(row.get("name") or ""), pattern=pattern,
                confirm_price=confirm, invalid_price=invalid)


def extract_new_signals(scan_result, cut=None):
    """从 scan_result.json dict 取 cut 当日新确认信号（归一化列表）。

    名单是近 15 日累计，只取 date == cut 的行——这正是「T 日新确认」。
    cut 缺省取 scan_result['cut']。
    """
    cut = str(cut or scan_result["cut"])[:10]
    out = []
    for key, pattern in _SCAN_KEYS.items():
        for row in scan_result.get(key) or []:
            if str(row.get("date"))[:10] == cut:
                out.append(normalize_signal(row, pattern))
    return out


def _ensure_header(path, fields):
    """文件不存在/为空则建表头；已存在则校验表头一致，绝不截断。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), None)
        if header != fields:
            raise ValueError(f"{path} 表头不符: {header} != {fields}")
        return False
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(fields)
    return True


def ensure_ledgers(raw_path=RAW_LEDGER, exec_path=EXEC_LEDGER):
    """建两本新账的表头（已存在则只校验）。返回新建了哪些。"""
    return dict(raw_created=_ensure_header(raw_path, RAW_FIELDS),
                exec_created=_ensure_header(exec_path, EXEC_FIELDS))


def _read_rows(path, fields):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def _key(row):
    return (row["signal_date"], row["code"], row["pattern"])


def append_raw(signals, recorded_at=None, definition_hash_value=None,
               path=RAW_LEDGER):
    """T 日信号入原始账本，append-only + 幂等。

    signals: normalize_signal 输出或 scan 名单行（行内须带 pattern，
    或先经 extract_new_signals）。空列表安全：只确保表头存在，不写行。
    返回 {added: [key...], skipped_duplicates: [key...], path}。
    全部校验通过后才落盘，坏行整批拒绝、不写半截。
    """
    recorded_at = recorded_at or _now_cst()
    dhash = definition_hash_value or definition_hash()
    norm = [normalize_signal(s) for s in signals]  # 先全校验
    _ensure_header(path, RAW_FIELDS)
    existing = {_key(r) for r in _read_rows(path, RAW_FIELDS)}
    added, skipped, to_write = [], [], []
    for s in norm:
        k = _key(s)
        if k in existing:
            skipped.append(k)
            continue
        existing.add(k)  # 同批内重复也幂等
        added.append(k)
        to_write.append(dict(
            s, confirm_price=f"{s['confirm_price']:.4f}",
            invalid_price=f"{s['invalid_price']:.4f}",
            recorded_at=recorded_at, definition_hash=dhash))
    if to_write:
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=RAW_FIELDS)
            w.writerows(to_write)
    return dict(added=added, skipped_duplicates=skipped, path=path)


def classify_executable(open_price, invalid_price, suspended=False,
                        limit_up_one_word=False, wait_days=0):
    """T+1 状态判定（纯函数）。返回 (status, reason)。

    顺序：停牌先判（等待/超 5 日取消）→ 开盘<=失效位放弃 →
    一字涨停未成交 → 其余可执行。
    """
    invalid_price = float(invalid_price)
    if suspended:
        if wait_days > MAX_WAIT_DAYS:
            return "取消", f"停牌等待{wait_days}日超{MAX_WAIT_DAYS}日，取消"
        return "等待", f"停牌，顺延再判（已等待{wait_days}日）"
    if open_price is None:
        raise ValueError("非停牌必须给 open_price")
    open_price = float(open_price)
    if open_price <= invalid_price:
        return "放弃", f"开盘{open_price:.4f}<=失效位{invalid_price:.4f}"
    if limit_up_one_word:
        return "未成交", "一字涨停，买不进"
    return "可执行", f"开盘{open_price:.4f}>失效位{invalid_price:.4f}"


def append_executable(rows, recorded_at=None, definition_hash_value=None,
                      path=EXEC_LEDGER):
    """追加 T+1 状态行到可执行账本，append-only + 幂等。

    每行须含 signal_date, code（或 sym）, pattern, check_date，
    以及二选一：
      a) status 已判好（可执行/放弃/未成交/等待/取消）+ 可选 reason；
      b) open_price + invalid_price（+ 可选 suspended /
         limit_up_one_word / wait_days），由 classify_executable 判定。
    幂等：同 (signal_date,code,pattern,check_date,status) 重复跳过；
    已有终局状态的信号再来任何状态行，跳过并报告 skipped_terminal。
    返回 {added, skipped_duplicates, skipped_terminal, path}。
    """
    recorded_at = recorded_at or _now_cst()
    dhash = definition_hash_value or definition_hash()
    norm = []
    for row in rows:  # 先全校验/判定，坏行整批拒绝
        row = dict(row)
        code, sym = _split_sym(row)
        pattern = _norm_pattern(row.get("pattern") or "")
        signal_date = str(row.get("signal_date") or "")[:10]
        check_date = str(row.get("check_date") or "")[:10]
        if len(signal_date) != 10 or len(check_date) != 10:
            raise ValueError(f"状态行缺 signal_date/check_date: {row!r}")
        invalid = row.get("invalid_price")
        if row.get("status"):
            status = str(row["status"]).strip()
            if status not in ALL_STATUSES:
                raise ValueError(f"未知状态: {status!r}")
            reason = str(row.get("reason") or "")
        else:
            if invalid is None:
                raise ValueError(f"自动判定须给 invalid_price: {row!r}")
            status, reason = classify_executable(
                row.get("open_price"), invalid,
                suspended=bool(row.get("suspended")),
                limit_up_one_word=bool(row.get("limit_up_one_word")),
                wait_days=int(row.get("wait_days") or 0))
            reason = str(row.get("reason") or reason)
        open_price = row.get("open_price")
        norm.append(dict(
            signal_date=signal_date, code=code, sym=sym,
            name=str(row.get("name") or ""), pattern=pattern,
            check_date=check_date, status=status,
            open_price="" if open_price is None else f"{float(open_price):.4f}",
            invalid_price="" if invalid is None else f"{float(invalid):.4f}",
            reason=reason, recorded_at=recorded_at,
            definition_hash=dhash))
    _ensure_header(path, EXEC_FIELDS)
    existing_rows = _read_rows(path, EXEC_FIELDS)
    seen = {(_key(r), r["check_date"], r["status"]) for r in existing_rows}
    terminal = {_key(r) for r in existing_rows
                if r["status"] in TERMINAL_STATUSES}
    added, skipped_dup, skipped_term, to_write = [], [], [], []
    for r in norm:
        k = _key(r)
        dup_key = (k, r["check_date"], r["status"])
        if dup_key in seen:
            skipped_dup.append(dup_key)
            continue
        if k in terminal:
            skipped_term.append((k, r["status"]))
            continue
        seen.add(dup_key)
        if r["status"] in TERMINAL_STATUSES:
            terminal.add(k)
        added.append(dup_key)
        to_write.append(r)
    if to_write:
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=EXEC_FIELDS).writerows(to_write)
    return dict(added=added, skipped_duplicates=skipped_dup,
                skipped_terminal=skipped_term, path=path)


def pending_executable(raw_path=RAW_LEDGER, exec_path=EXEC_LEDGER):
    """原始账里还没有终局状态的信号（待 T+1/复牌判定），含等待天数。"""
    raw = _read_rows(raw_path, RAW_FIELDS)
    exec_rows = _read_rows(exec_path, EXEC_FIELDS)
    terminal = {_key(r) for r in exec_rows
                if r["status"] in TERMINAL_STATUSES}
    waits = {}
    for r in exec_rows:
        if r["status"] == "等待":
            waits[_key(r)] = waits.get(_key(r), 0) + 1
    out = []
    for r in raw:
        if _key(r) in terminal:
            continue
        out.append(dict(r, wait_days=waits.get(_key(r), 0)))
    return out


def _replay_key(row):
    """回放比对键：归一化行或 scan 行都可；pattern 缺失时留空串。"""
    code, _ = _split_sym(row)
    date = str(row.get("signal_date") or row.get("date") or "")[:10]
    pattern = row.get("pattern") or ""
    if pattern:
        pattern = _norm_pattern(pattern)
    return (date, code, pattern)


def replay_check(yesterday_report_list, today_rescan_list):
    """逐日回放校验：昨日报告名单 vs 今日重扫的昨日名单。

    两边元素为归一化行或 scan 名单行（带 pattern 才能分形态比对；
    extract_new_signals 输出可直接用）。返回：
      {consistent, common, only_in_yesterday, only_in_today,
       differences: [{key, side, reason_category}]}
    reason_category 是占位分类，报警后人工/后续逻辑填实：
    跳空剔除 / 数据修正 / 除权 / 未知。默认「待分类」。
    """
    y = {_replay_key(r) for r in yesterday_report_list}
    t = {_replay_key(r) for r in today_rescan_list}
    only_y = sorted(y - t)
    only_t = sorted(t - y)
    diffs = ([dict(key=k, side="昨日有今日无（疑似重绘消失）",
                   reason_category="待分类（跳空剔除/数据修正/除权/未知）")
              for k in only_y] +
             [dict(key=k, side="今日多出昨日无（疑似补报）",
                   reason_category="待分类（跳空剔除/数据修正/除权/未知）")
              for k in only_t])
    return dict(consistent=not diffs, common=len(y & t),
                only_in_yesterday=only_y, only_in_today=only_t,
                differences=diffs)
