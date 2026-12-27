#!/usr/bin/env python3
"""个股事件风险与 ST/退市风险核查（只读风险标注，不修改任何冻结信号口径）。

四层风险核查（明确暴露每一层状态 + 否定词防误报 + 高危雷区全覆盖 + 解禁按近期升序查）：
  1. ST / *ST / 退市整理期风险（名称检测 + 主板近20日疑似5%涨跌幅异常 + 低流动性 amt20<5000万）
  2. A 股财报业绩雷高发日历窗口（1/15-31、4/15-30、7/1-15、8/20-31、10/20-31）
  3. 未来 25 自然日内限售股解禁（东方财富 RPT_LIFT_STAGE，按 FREE_DATE >= cut 升序查前 20 笔）
  4. 近 15 日重大风险公告标题扫描（东方财富公告接口 page_size=50，含否定词防误报与留置/冻结/违约/下修/询价转让等雷区）
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
KDATA = REPO.parents[1] / "kdata"

EARNINGS_WINDOWS = [
    ((1, 15), (1, 31), "年报业绩预告高发窗口"),
    ((4, 15), (4, 30), "年报/一季报压哨披露雷区"),
    ((7, 1), (7, 15), "中报业绩预告窗口"),
    ((8, 20), (8, 31), "中报压哨披露雷区"),
    ((10, 20), (10, 31), "三季报压哨披露雷区"),
]

# Negation, convertible-bond guard, and hard-positive overrides for real A-share filings
_RE_REDUCE_HARD = re.compile(r"(拟减持|拟通过.{0,16}减持|减持计划预披露|减持股份预披露|违规减持|被动减持)")
_RE_NO_REDUCE = re.compile(
    r"(承诺.{0,24}不.{0,14}减持|不减持|未减持|未实施.{0,6}减持|终止.{0,8}减持|停止.{0,8}减持|"
    r"取消.{0,8}减持|放弃.{0,8}减持|不实施.{0,8}减持|减持.{0,8}(?:数量|股份)为\s*0)"
)
_RE_UNLOCK = re.compile(
    r"(解禁|解除限售|限售股(?:份)?上市流通|首发(?:前)?(?:部分)?(?:已发行)?股(?:份)?上市流通|"
    r"首次公开发行(?:前)?(?:部分)?(?:已发行)?(?:限售)?股(?:份)?上市流通|战略配售股(?:份)?上市流通|"
    r"向特定对象发行.{0,10}上市流通|非公开发行.{0,10}上市流通)"
)
_RE_NO_UNLOCK = re.compile(r"(不解禁|暂不解禁|延期解禁|解锁条件未成就|暂缓解除限售|不予解除限售)")
_RE_CB_RESET = re.compile(r"(转债|可转债|转股价格)")
_RE_POS_EARN = re.compile(r"(预增|略增|扭亏|大幅增长|同比上升|业绩上修|向上修正业绩|上调.{0,8}业绩)")
_RE_UP_REVISE = re.compile(r"(上修|上调|预增|扭亏|向上修正)")
_RE_NEG_EARN_LOSS = re.compile(r"(预亏|首亏|续亏|盈转亏|转亏|预计.{0,14}亏损)")
_RE_NO_LOSS = re.compile(r"(扭亏|不构成.{0,6}亏损|未发生.{0,6}亏损)")
_RE_NO_LOSS_PRIOR = re.compile(r"(扭亏|不构成.{0,6}亏损|未发生.{0,6}亏损|上年同期亏损|同期亏损)")
_RE_NEG_EARN_DROP = re.compile(
    r"(预减|略减|业绩下修|业绩预告向下修正|向下修正.{0,8}业绩|业绩(?:预告|快报)修正|"
    r"净利润.{0,18}(?:下降|下滑|减少|预减))"
)
_RE_EARN_NEUTRAL = re.compile(r"(业绩预告|业绩快报)")
_RE_FREEZE_HARD = re.compile(r"(再冻结|新增.{0,6}冻结|被司法冻结|被轮候冻结|被冻结|继续冻结|司法拍卖|司法变卖)")
_RE_NO_FREEZE = re.compile(r"(解除.{0,8}(?:司法|轮候)?冻结|解冻)")
_RE_DELIST_HARD = re.compile(
    r"(继续实施.{0,12}风险警示|叠加实施.{0,12}风险警示|仍被实施.{0,12}风险警示|"
    r"可能被终止上市|终止上市决定|拟实施.{0,12}风险警示|被实施.{0,12}风险警示)"
)
_RE_NO_DELIST = re.compile(r"(不存在退市|不存在终止上市|撤销.{0,14}风险警示|申请撤销.{0,14}风险警示)")

# Ordered rules: (tag, match_regex, negate_regex_or_None, hard_positive_override_or_None)
NOTICE_RULES: list[tuple[str, re.Pattern[str], re.Pattern[str] | None, re.Pattern[str] | None]] = [
    ("减持公告", re.compile(r"(拟减持|减持计划|减持股份|大宗交易减持|集中竞价减持|违规减持|被动减持|减持)"),
     _RE_NO_REDUCE, _RE_REDUCE_HARD),
    ("询价转让(变相减持)", re.compile(r"(询价转让)"), re.compile(r"(终止.{0,8}询价转让|取消.{0,8}询价转让)"), None),
    ("解禁公告", _RE_UNLOCK, _RE_NO_UNLOCK, None),
    ("立案调查", re.compile(r"(立案|被调查)"), re.compile(r"(不予立案|撤案|解除立案|撤销立案)"), None),
    ("高管留置/涉案", re.compile(r"(留置|采取强制措施|刑事拘留|逮捕)"), re.compile(r"(解除留置|解除强制措施)"), None),
    ("行政处罚", re.compile(r"(行政处罚|市场禁入)"), None, None),
    ("监管处分/警示", re.compile(r"(公开谴责|通报批评|警示函|责令改正|监管谈话)"), None, None),
    ("交易所问询/关注", re.compile(r"(问询函|关注函|监管工作函)"), None, None),
    ("股权/账户冻结", re.compile(r"(司法冻结|轮候冻结|银行账户.{0,10}冻结|股份.{0,10}冻结|资金.{0,10}冻结|司法拍卖|司法变卖)"),
     _RE_NO_FREEZE, _RE_FREEZE_HARD),
    ("债务违约/破产重整", re.compile(r"(债务违约|质押违约|未能清偿到期债务|违约风险|强制平仓|破产清算|破产重整|预重整|申请破产|被申请破产)"),
     re.compile(r"(不存在.{0,8}违约|未发生.{0,8}违约|撤回破产申请|不予受理破产)"), None),
    ("异常停牌核查", re.compile(r"(停牌核查)"), None, None),
    ("退市/*ST风险", re.compile(r"(退市|\*ST|风险警示|终止上市)"), _RE_NO_DELIST, _RE_DELIST_HARD),
    ("重大诉讼/仲裁", re.compile(r"(重大诉讼|重大仲裁)"), None, None),
]

HIGH_RISK_TOKENS = (
    "ST", "退市", "立案", "留置", "涉案", "处罚", "预亏", "亏损", "下修", "预减",
    "解禁", "减持", "询价转让", "冻结", "违约", "破产", "重整", "停牌核查", "司法拍卖",
)


def classify_notice_title(title: str) -> list[str]:
    """Classify a single A-share announcement title into risk tags with negation, CB, and hard-positive guards."""
    t = str(title or "")
    if not t:
        return []
    hits: list[str] = []
    for tag, pat, neg, hard_pos in NOTICE_RULES:
        if pat.search(t):
            has_hard = hard_pos is not None and hard_pos.search(t) is not None
            if not has_hard and neg is not None and neg.search(t):
                continue
            hits.append(tag)

    # Earnings rules (guarded against convertible-bond price resets like '不向下修正转股价格' and positive news)
    is_cb_only = _RE_CB_RESET.search(t) is not None and "业绩" not in t
    earn_neg_hit = False
    if _RE_NEG_EARN_LOSS.search(t) and not _RE_NO_LOSS.search(t):
        hits.append("业绩预亏")
        earn_neg_hit = True
    if not is_cb_only and _RE_NEG_EARN_DROP.search(t):
        if not _RE_POS_EARN.search(t) and not _RE_UP_REVISE.search(t):
            hits.append("业绩预减/下修")
            earn_neg_hit = True
    if "业绩预亏" not in hits and "亏损" in t and not _RE_NO_LOSS_PRIOR.search(t):
        hits.append("业绩亏损")
        earn_neg_hit = True
    if not earn_neg_hit and _RE_EARN_NEUTRAL.search(t) and not _RE_POS_EARN.search(t):
        hits.append("业绩预告(核实盈亏)")

    return hits


def check_earnings_window(cut: str) -> str | None:
    dt = datetime.strptime(cut[:10], "%Y-%m-%d")
    md = (dt.month, dt.day)
    for start_md, end_md, label in EARNINGS_WINDOWS:
        if start_md <= md <= end_md:
            return label
    return None


def check_st_name(name: str) -> list[str]:
    flags = []
    up = str(name or "").upper()
    if "ST" in up:
        flags.append("ST/*ST风险股")
    if "退" in up:
        flags.append("退市整理风险")
    return flags


def check_local_bar_risks(sym: str, cut: str, kdata_dir: Path = KDATA) -> tuple[list[str], str]:
    """Return (flags, status) where status is 'ok' / 'missing' / 'error:<msg>'."""
    flags: list[str] = []
    p = kdata_dir / "parquet" / "day" / "none" / sym[:2].upper() / f"{sym[2:]}.parquet"
    if not p.is_file():
        return flags, "missing"
    try:
        df = pd.read_parquet(p, columns=["datetime", "close", "volume"]).rename(columns={"datetime": "date"})
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df[df["date"] <= pd.Timestamp(cut)].sort_values("date").tail(21)
        if len(df) >= 5:
            amt20 = float((df["close"] * df["volume"]).tail(20).mean())
            if amt20 < 50e6:
                flags.append(f"低流动性(20日均额{amt20/1e8:.2f}亿<0.5亿)")
            code = sym[2:]
            if not code.startswith(("688", "689", "300", "301", "8", "4", "920")):
                rets = df["close"].pct_change().dropna().abs().values
                if len(rets) >= 10 and rets.max() <= 0.053 and (rets >= 0.047).sum() >= 3:
                    flags.append("疑似5%涨跌幅(ST波动特征)")
        return flags, "ok"
    except Exception as exc:
        return flags, f"error:{type(exc).__name__}:{str(exc)[:80]}"


def _http_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def fetch_upcoming_unlocks(code6: str, cut: str, horizon_days: int = 25,
                           timeout: float = 5.0) -> tuple[list[str], bool, str]:
    """Query EastMoney RPT_LIFT_STAGE ascending from `cut` so near-term unlocks are never truncated."""
    cut_s = cut[:10]
    flt = urllib.parse.quote(f"(SECURITY_CODE=\"{code6}\")(FREE_DATE>='{cut_s}')")
    url = (
        "https://datacenter-web.eastmoney.com/api/data/v1/get"
        f"?reportName=RPT_LIFT_STAGE&columns=SECURITY_CODE,FREE_DATE,FREE_SHARES,FREE_RATIO"
        f"&filter={flt}&pageSize=20&sortColumns=FREE_DATE&sortTypes=1"
    )
    try:
        data = _http_json(url, timeout=timeout)
        rows = (data.get("result") or {}).get("data") or []
    except Exception as exc:
        return [], False, f"{type(exc).__name__}:{str(exc)[:80]}"
    d0 = datetime.strptime(cut_s, "%Y-%m-%d").date()
    d1 = d0 + timedelta(days=horizon_days)
    flags = []
    for r in rows:
        fd = str(r.get("FREE_DATE") or "")[:10]
        if len(fd) != 10:
            continue
        try:
            fdt = datetime.strptime(fd, "%Y-%m-%d").date()
        except ValueError:
            continue
        if d0 <= fdt <= d1:
            ratio = r.get("FREE_RATIO")
            rtxt = f"占比{float(ratio)*100:.1f}%" if ratio is not None else ""
            flags.append(f"限售解禁({fd}{' ' + rtxt if rtxt else ''})")
    return flags, True, ""


def fetch_recent_risk_notices(code6: str, cut: str, lookback_days: int = 15,
                              timeout: float = 5.0) -> tuple[list[str], bool, str]:
    """Scan recent stock announcements (page_size=50) with negation-aware blowup keyword rules."""
    url = f"https://np-anotice-stock.eastmoney.com/api/security/ann?page_size=50&page_index=1&ann_type=A&stock_list={code6}"
    try:
        data = _http_json(url, timeout=timeout)
        rows = (data.get("data") or {}).get("list") or []
    except Exception as exc:
        return [], False, f"{type(exc).__name__}:{str(exc)[:80]}"
    d1 = datetime.strptime(cut[:10], "%Y-%m-%d").date()
    d0 = d1 - timedelta(days=lookback_days)
    seen_tags: set[str] = set()
    flags: list[str] = []
    for r in rows:
        nd = str(r.get("notice_date") or "")[:10]
        title = str(r.get("title") or "")
        if len(nd) == 10:
            try:
                ndt = datetime.strptime(nd, "%Y-%m-%d").date()
                if ndt < d0 or ndt > d1 + timedelta(days=2):
                    continue
            except ValueError:
                pass
        for tag in classify_notice_title(title):
            if tag not in seen_tags:
                seen_tags.add(tag)
                flags.append(f"{tag}({nd})")
    return flags, True, ""


def check_stock_events(sym: str, name: str, cut: str, online: bool = True,
                       kdata_dir: Path = KDATA, timeout: float = 5.0,
                       capped_offline: bool = False) -> dict[str, Any]:
    code6 = sym[2:] if sym[:2].lower() in ("sh", "sz", "bj") else sym
    code6 = code6.zfill(6)
    flags: list[str] = []
    errors: list[str] = []

    flags.extend(check_st_name(name))
    bar_flags, bar_status = check_local_bar_risks(sym, cut, kdata_dir=kdata_dir)
    flags.extend(bar_flags)
    if bar_status.startswith("error:"):
        errors.append(f"本地日线读取异常({bar_status})")

    ew = check_earnings_window(cut)
    if ew:
        flags.append(ew)

    if capped_offline:
        unlock_status = "skipped_cap"
        notice_status = "skipped_cap"
        online_status = "超上限降级离线"
        online_ok = False
    elif not online:
        unlock_status = "skipped_offline"
        notice_status = "skipped_offline"
        online_status = "离线模式(未查解禁/公告)"
        online_ok = False
    else:
        u_flags, u_ok, u_err = fetch_upcoming_unlocks(code6, cut, timeout=timeout)
        n_flags, n_ok, n_err = fetch_recent_risk_notices(code6, cut, timeout=timeout)
        flags.extend(u_flags)
        flags.extend(n_flags)
        unlock_status = "ok" if u_ok else "failed"
        notice_status = "ok" if n_ok else "failed"
        if u_err:
            errors.append(f"解禁接口失败({u_err})")
        if n_err:
            errors.append(f"公告接口失败({n_err})")
        if u_ok and n_ok:
            online_status = "全在线(解禁+公告)"
            online_ok = True
        elif u_ok and not n_ok:
            online_status = "部分在线(公告失败)"
            online_ok = False
        elif n_ok and not u_ok:
            online_status = "部分在线(解禁失败)"
            online_ok = False
        else:
            online_status = "在线失败(降级离线)"
            online_ok = False

    joined = "".join(flags)
    level = "高风险" if any(k in joined for k in HIGH_RISK_TOKENS) else ("注意" if flags else "干净")
    return dict(
        sym=sym, code=code6, name=name, cut=cut,
        risk_level=level,
        flags=flags,
        online_checked=online_ok,
        online_status=online_status,
        unlock_status=unlock_status,
        notice_status=notice_status,
        local_bar_status=bar_status,
        errors=errors,
    )


def summarize_event_check(items: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(items)
    warn_count = sum(1 for x in items if x.get("flags"))
    full_online = sum(1 for x in items if x.get("online_status") == "全在线(解禁+公告)")
    partial_online = sum(1 for x in items if str(x.get("online_status", "")).startswith("部分在线"))
    online_failed = sum(1 for x in items if x.get("online_status") == "在线失败(降级离线)")
    capped_skipped = sum(1 for x in items if x.get("online_status") == "超上限降级离线")
    offline_skipped = sum(1 for x in items if str(x.get("online_status", "")).startswith("离线模式"))
    local_bar_errors = sum(1 for x in items if str(x.get("local_bar_status", "")).startswith("error:"))

    degraded = (partial_online + online_failed + capped_skipped + offline_skipped + local_bar_errors) > 0
    if total == 0:
        status_label = "无候选需核查"
    elif not degraded:
        status_label = f"全在线完成({full_online}/{total})"
    elif online_failed == total:
        status_label = f"⚠️ 全部在线失败已降级离线(0/{total}，解禁/公告未查)"
    elif offline_skipped == total:
        status_label = f"离线模式(0/{total}，未查解禁/公告)"
    else:
        parts = [f"全在线{full_online}"]
        if partial_online:
            parts.append(f"部分失败{partial_online}")
        if online_failed:
            parts.append(f"全失败{online_failed}")
        if capped_skipped:
            parts.append(f"超上限降级{capped_skipped}")
        if offline_skipped:
            parts.append(f"离线{offline_skipped}")
        if local_bar_errors:
            parts.append(f"本地读盘错{local_bar_errors}")
        status_label = "⚠️ 非完整在线(" + "/".join(parts) + f"，共{total}只)"

    return dict(
        total=total,
        warn_count=warn_count,
        full_online=full_online,
        partial_online=partial_online,
        online_failed=online_failed,
        capped_skipped=capped_skipped,
        offline_skipped=offline_skipped,
        local_bar_errors=local_bar_errors,
        degraded=degraded,
        status_label=status_label,
    )


def batch_check_candidates(candidates: list[dict[str, Any]], cut: str, online: bool = True,
                           max_online: int = 40, kdata_dir: Path = KDATA) -> list[dict[str, Any]]:
    """Run read-only event/ST check on confirmed + forming candidates containing {sym, name, form}."""
    seen: dict[str, int] = {}
    out: list[dict[str, Any]] = []
    online_cnt = 0
    for c in candidates:
        sym = str(c.get("sym") or "")
        if not sym:
            continue
        flab = str(c.get("form") or "")
        if sym in seen:
            # Merge form tags if same stock appears in both confirmed & forming lists
            existing = out[seen[sym]]
            if flab and flab not in existing["form"].split("/"):
                existing["form"] = (existing["form"] + "/" + flab).strip("/")
            continue
        seen[sym] = len(out)
        if online and online_cnt < max_online:
            online_cnt += 1
            res = check_stock_events(sym, str(c.get("name") or ""), cut, online=True, kdata_dir=kdata_dir)
        elif online:
            res = check_stock_events(sym, str(c.get("name") or ""), cut, online=False, capped_offline=True, kdata_dir=kdata_dir)
        else:
            res = check_stock_events(sym, str(c.get("name") or ""), cut, online=False, kdata_dir=kdata_dir)
        res["form"] = flab
        out.append(res)
    return out
