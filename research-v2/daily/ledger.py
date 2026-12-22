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
     等待（停牌，顺延再判）/ 取消（停牌等待超 5 日）/
     待核验（开盘价或失效价为 NaN/Inf/非正/缺失/无法解析，
     数据异常不作终局判定，修正后可再判）。
     只追加，不回改原始账本；终局状态（可执行/放弃/未成交/取消）
     写入后同一信号不再接受新状态行；等待/待核验非终局。
     执行日期（check_date）早于信号日期的行整批拒绝入账。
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
import math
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
PENDING_STATUSES = {"等待", "待核验"}  # 非终局：之后可再追加状态行
ALL_STATUSES = TERMINAL_STATUSES | PENDING_STATUSES
MAX_WAIT_DAYS = 5  # 停牌等待超 5 日取消（audit 第六节）

# 回放字段比对容差：原始账价格存 4 位小数，与重扫全精度值比对时
# 舍入差最大 5e-5，容差取 1e-4（百分之一跳动价）吸收舍入噪声，
# 真实的价格/宽度变化（>=1 分钱量级）仍会报警。
REPLAY_PRICE_TOL = 1e-4
REPLAY_WIDTH_TOL = 1e-4
REPLAY_FIELDS = ("confirm_price", "invalid_price", "anchor_date",
                 "risk_width", "strategy_version")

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


def _parse_date(value, field):
    """严格解析 YYYY-MM-DD，返回 date；格式不对/日期不存在抛 ValueError。"""
    s = str(value or "")[:10]
    try:
        d = datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        raise ValueError(f"{field} 不是有效日期(YYYY-MM-DD): {value!r}")
    if d.isoformat() != s:  # 拒 2026-2-3 这类非零填充写法
        raise ValueError(f"{field} 不是有效日期(YYYY-MM-DD): {value!r}")
    return d


def _price_problem(label, value):
    """价格校验：有限正数返回 None，否则返回问题描述。

    NaN 的比较恒为 False、+Inf 能过 `> 0` 检查——两者都必须在这里
    显式拦下，否则会一路滑进「可执行」终局判定。
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return f"{label}缺失"
    if isinstance(value, bool):
        return f"{label}为布尔值{value!r}，不是价格"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return f"{label}无法解析为价格: {value!r}"
    if math.isnan(f):
        return f"{label}为NaN"
    if math.isinf(f):
        return f"{label}为{'+' if f > 0 else '-'}Inf"
    if f <= 0:
        return f"{label}非正: {f:g}"
    return None


def _fmt_price_cell(value):
    """账本价格单元格：有限数存 4 位小数；NaN/Inf 原样留痕（可解析
    回 float，作审计证据）；缺失/无法解析/布尔存空，原文在 reason 里。"""
    if value is None or isinstance(value, bool):
        return ""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return ""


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
    signal_date = _parse_date(
        row.get("signal_date") or row.get("date"), "signal_date").isoformat()
    if "confirm_price" in row and "invalid_price" in row:
        confirm, invalid = row["confirm_price"], row["invalid_price"]
    else:
        cf, invf = _SCAN_FIELDS[pattern]
        if cf not in row or invf not in row:
            raise ValueError(
                f"{pattern} 信号缺 {cf}/{invf} 字段: {sorted(row)}")
        confirm, invalid = row[cf], row[invf]
    problems = [p for p in (_price_problem("确认价", confirm),
                            _price_problem("失效价", invalid)) if p]
    if problems:  # 原始账无状态列，坏价整批拒绝，不入账
        raise ValueError("价格校验失败: " + "；".join(problems))
    confirm, invalid = float(confirm), float(invalid)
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

    顺序：价格校验 → 停牌（等待/超 5 日取消）→ 开盘<=失效位放弃 →
    一字涨停未成交 → 其余可执行。

    价格校验：开盘价或失效价为 NaN/Inf/非正/缺失/无法解析，一律
    「待核验」（非终局，数据修正后可再判），绝不滑进可执行/放弃
    等终局。唯一例外：停牌时开盘价本就不存在（数据源常给
    None/NaN），不参与校验；但失效价停牌时仍校验——它来自原始
    账本，坏了要立刻暴露，不能被「等待」掩盖到复牌。
    """
    problems = []
    p = _price_problem("失效价", invalid_price)
    if p:
        problems.append(p)
    if not suspended:
        p = _price_problem("开盘价", open_price)
        if p:
            problems.append(p)
    if problems:
        return "待核验", ("数据待核验：" + "；".join(problems)
                          + "，不作可执行/放弃判定")
    invalid_price = float(invalid_price)
    if suspended:
        if wait_days > MAX_WAIT_DAYS:
            return "取消", f"停牌等待{wait_days}日超{MAX_WAIT_DAYS}日，取消"
        return "等待", f"停牌，顺延再判（已等待{wait_days}日）"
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
      a) status 已判好（可执行/放弃/未成交/等待/取消/待核验）
         + 可选 reason；
      b) open_price + invalid_price（+ 可选 suspended /
         limit_up_one_word / wait_days），由 classify_executable 判定。
    校验（任一不过，整批拒绝、不写半截）：
      - check_date 早于 signal_date → ValueError 拒绝入账；
        日期须为真实存在的 YYYY-MM-DD。
      - 价格异常（NaN/Inf/非正/缺失/无法解析）→ 状态改判
        「待核验」入账留痕，不作终局。自动判定 b) 缺价即待核验；
        预判 a) 只校验已提供的价格（未提供则信任调用方判定），
        已提供但异常时原状态不采信、改判待核验。停牌语义的
        等待/取消（或 suspended=True）不校验开盘价。
    幂等：同 (signal_date,code,pattern,check_date,status) 重复跳过；
    已有终局状态的信号再来任何状态行，跳过并报告 skipped_terminal；
    待核验非终局，数据修正后同日/次日可再判出终局。
    返回 {added, skipped_duplicates, skipped_terminal,
          pending_verification（本次新增的待核验行键）, path}。
    """
    recorded_at = recorded_at or _now_cst()
    dhash = definition_hash_value or definition_hash()
    norm = []
    for row in rows:  # 先全校验/判定，坏行整批拒绝
        row = dict(row)
        code, sym = _split_sym(row)
        pattern = _norm_pattern(row.get("pattern") or "")
        signal_d = _parse_date(row.get("signal_date"), "signal_date")
        check_d = _parse_date(row.get("check_date"), "check_date")
        if check_d < signal_d:
            raise ValueError(
                f"执行日期{check_d}早于信号日期{signal_d}，拒绝入账: "
                f"{code} {pattern}")
        signal_date, check_date = signal_d.isoformat(), check_d.isoformat()
        invalid = row.get("invalid_price")
        open_price = row.get("open_price")
        if row.get("status"):
            status = str(row["status"]).strip()
            if status not in ALL_STATUSES:
                raise ValueError(f"未知状态: {status!r}")
            reason = str(row.get("reason") or "")
            problems = []
            if invalid is not None:
                p = _price_problem("失效价", invalid)
                if p:
                    problems.append(p)
            if (open_price is not None and not row.get("suspended")
                    and status not in ("等待", "取消")):
                p = _price_problem("开盘价", open_price)
                if p:
                    problems.append(p)
            if problems:
                detail = "数据待核验：" + "；".join(problems)
                if status != "待核验":
                    detail += f"；原状态「{status}」未采信"
                reason = detail + (f"；{reason}" if reason else "")
                status = "待核验"
        else:
            status, auto_reason = classify_executable(
                open_price, invalid,
                suspended=bool(row.get("suspended")),
                limit_up_one_word=bool(row.get("limit_up_one_word")),
                wait_days=int(row.get("wait_days") or 0))
            reason = str(row.get("reason") or "")
            if status == "待核验" and reason:
                # 调用方 reason 不许盖掉数据异常明细
                reason = auto_reason + "；" + reason
            elif not reason:
                reason = auto_reason
        norm.append(dict(
            signal_date=signal_date, code=code, sym=sym,
            name=str(row.get("name") or ""), pattern=pattern,
            check_date=check_date, status=status,
            open_price=_fmt_price_cell(open_price),
            invalid_price=_fmt_price_cell(invalid),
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
                skipped_terminal=skipped_term,
                pending_verification=[(_key(r), r["check_date"],
                                       r["status"])
                                      for r in to_write
                                      if r["status"] == "待核验"],
                path=path)


def pending_executable(raw_path=RAW_LEDGER, exec_path=EXEC_LEDGER):
    """原始账里还没有终局状态的信号（待 T+1/复牌/数据修正判定）。

    每行附 wait_days（已「等待」行数，停牌顺延计数）与
    verify_days（已「待核验」行数，数据异常悬置计数，不计入
    停牌等待、不触发超 5 日取消）。
    """
    raw = _read_rows(raw_path, RAW_FIELDS)
    exec_rows = _read_rows(exec_path, EXEC_FIELDS)
    terminal = {_key(r) for r in exec_rows
                if r["status"] in TERMINAL_STATUSES}
    waits, verifies = {}, {}
    for r in exec_rows:
        if r["status"] == "等待":
            waits[_key(r)] = waits.get(_key(r), 0) + 1
        elif r["status"] == "待核验":
            verifies[_key(r)] = verifies.get(_key(r), 0) + 1
    out = []
    for r in raw:
        if _key(r) in terminal:
            continue
        out.append(dict(r, wait_days=waits.get(_key(r), 0),
                        verify_days=verifies.get(_key(r), 0)))
    return out


def _replay_key(row):
    """回放比对键：归一化行或 scan 行都可；pattern 缺失时留空串。"""
    code, _ = _split_sym(row)
    date = str(row.get("signal_date") or row.get("date") or "")[:10]
    pattern = row.get("pattern") or ""
    if pattern:
        pattern = _norm_pattern(pattern)
    return (date, code, pattern)


def _first_present(row, names):
    """按别名优先级取第一个有值的字段；全缺/空值返回 None。"""
    for n in names:
        if n in row:
            v = row[n]
            if v is not None and not (isinstance(v, str) and not v.strip()):
                return v
    return None


def _as_number_or_raw(value):
    """能解析成 float 的返回 float（账本 CSV 字符串价同此），
    否则原样返回字符串参与比对（坏值与坏值相同也如实呈现）。"""
    if isinstance(value, bool):
        return str(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value).strip()


def _replay_fields(row):
    """抽一行信号的回放比对字段，缺失为 None。

    别名（同一语义槽，跨别名可比）：
      confirm_price ← confirm_price / 平台 E / trough·VCP close
      invalid_price ← invalid_price / 平台 P / trough·VCP stop
      anchor_date   ← anchor_date / t0_date（平台锚点日）
      risk_width    ← risk_width / width（平台 (E-P)/E）；
                      未给则按 (确认价-失效价)/确认价 推导，
                      与平台 width 同口径
      strategy_version ← strategy_version / definition_hash
                      （冻结定义指纹即策略版本）
    """
    pattern = row.get("pattern") or ""
    if pattern:
        pattern = _norm_pattern(pattern)
    if pattern in _SCAN_FIELDS:
        cf, invf = _SCAN_FIELDS[pattern]
        confirm_names = ["confirm_price", cf]
        invalid_names = ["invalid_price", invf]
    else:  # pattern 缺失时按平台优先兜底
        confirm_names = ["confirm_price", "E", "close"]
        invalid_names = ["invalid_price", "P", "stop"]
    confirm = _first_present(row, confirm_names)
    invalid = _first_present(row, invalid_names)
    anchor = _first_present(row, ["anchor_date", "t0_date"])
    width = _first_present(row, ["risk_width", "width"])
    if width is None and confirm is not None and invalid is not None:
        c, i = _as_number_or_raw(confirm), _as_number_or_raw(invalid)
        if (isinstance(c, float) and isinstance(i, float)
                and math.isfinite(c) and math.isfinite(i) and c > 0):
            width = (c - i) / c
    version = _first_present(row, ["strategy_version", "definition_hash"])
    return dict(
        confirm_price=None if confirm is None
        else _as_number_or_raw(confirm),
        invalid_price=None if invalid is None
        else _as_number_or_raw(invalid),
        anchor_date=None if anchor is None else str(anchor)[:10],
        risk_width=None if width is None else _as_number_or_raw(width),
        strategy_version=None if version is None else str(version).strip())


def _replay_index(rows, side_label):
    """名单 → {key: fields}；同名单内重复键单独报告，不静默覆盖。"""
    index, duplicates = {}, []
    for r in rows:
        k = _replay_key(r)
        if k in index:
            duplicates.append(dict(key=k, side=f"{side_label}名单内重复键"))
            continue
        index[k] = _replay_fields(r)
    return index, duplicates


def replay_check(yesterday_report_list, today_rescan_list,
                 price_tol=REPLAY_PRICE_TOL, width_tol=REPLAY_WIDTH_TOL):
    """逐日回放校验：昨日报告名单 vs 今日重扫的昨日名单。

    两边元素为归一化行、原始账行或 scan 名单行（带 pattern 才能
    分形态比对；extract_new_signals 输出可直接用）。比对两层：
      1. 键集合（signal_date, code, pattern）：昨日有今日无 /
         今日多出昨日无；
      2. 共同键的字段：确认价、失效价、锚点日期、风险宽度、
         策略版本（别名与风险宽度口径见 _replay_fields）。
    数值字段按容差比对（默认 1e-4，吸收原始账 4 位小数舍入）；
    非有限数（NaN/Inf）即使两边相同也记差异——那是坏数据，
    不是一致。字段只在一边出现时不判不一致（昨日原始账行带
    definition_hash、今日 extract 行不带，是既定接线形态），
    但记入 uncompared_fields 明示未比；要比版本/锚点，
    调用方须两边都给该字段。两边都缺的字段不比也不记。
    同一名单内重复键记差异（字段比对取首次出现行）。

    返回 {consistent, common, only_in_yesterday, only_in_today,
          field_differences: [{key, field, yesterday, today}],
          uncompared_fields: [{key, field, present_in}],
          duplicates: [{key, side}],
          differences: [{key, side, reason_category, ...}]}
    differences 汇总键差异+字段差异+重复键；reason_category 是
    占位分类，报警后人工/后续逻辑填实：跳空剔除 / 数据修正 /
    除权 / 未知。默认「待分类」。
    """
    for name, tol in (("price_tol", price_tol), ("width_tol", width_tol)):
        if not (isinstance(tol, (int, float))
                and math.isfinite(tol) and tol >= 0):
            raise ValueError(f"{name} 须为非负有限数: {tol!r}")
    y, dup_y = _replay_index(yesterday_report_list, "昨日")
    t, dup_t = _replay_index(today_rescan_list, "今日")
    only_y = sorted(set(y) - set(t))
    only_t = sorted(set(t) - set(y))
    category = "待分类（跳空剔除/数据修正/除权/未知）"
    diffs = ([dict(key=k, side="昨日有今日无（疑似重绘消失）",
                   reason_category=category) for k in only_y] +
             [dict(key=k, side="今日多出昨日无（疑似补报）",
                   reason_category=category) for k in only_t])
    field_diffs, uncompared = [], []
    for k in sorted(set(y) & set(t)):
        for field in REPLAY_FIELDS:
            yv, tv = y[k][field], t[k][field]
            if yv is None or tv is None:
                if (yv is None) != (tv is None):
                    uncompared.append(dict(
                        key=k, field=field,
                        present_in="昨日" if yv is not None else "今日"))
                continue
            if field in ("confirm_price", "invalid_price", "risk_width"):
                tol = width_tol if field == "risk_width" else price_tol
                same = (isinstance(yv, float) and isinstance(tv, float)
                        and math.isfinite(yv) and math.isfinite(tv)
                        and abs(yv - tv) <= tol)
                if not same and yv == tv and not isinstance(yv, float):
                    same = True  # 两边同一坏字符串，如实算一致呈现
            else:
                same = yv == tv
            if not same:
                field_diffs.append(dict(key=k, field=field,
                                        yesterday=yv, today=tv))
                diffs.append(dict(key=k, side="共同信号字段不一致",
                                  field=field, yesterday=yv, today=tv,
                                  reason_category=category))
    duplicates = dup_y + dup_t
    diffs += [dict(d, reason_category=category) for d in duplicates]
    return dict(consistent=not diffs, common=len(set(y) & set(t)),
                only_in_yesterday=only_y, only_in_today=only_t,
                field_differences=field_diffs,
                uncompared_fields=uncompared, duplicates=duplicates,
                differences=diffs)
