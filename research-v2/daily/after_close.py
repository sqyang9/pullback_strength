"""Bridge local kdata raw bars to the frozen v2 daily scanner."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, date
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import signals as S

HERE = Path(__file__).resolve().parent
KDATA = HERE.parents[3] / "kdata"
RUNS = HERE.parent / "local_runs"
CACHE = RUNS / "qfq"
LIST_URL = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
            "Market_Center.getHQNodeData?page={}&num=100&sort=symbol&asc=1&node=hs_a&symbol=&_s_r_a=init")


def universe():
    names = {}
    for page in range(1, 81):
        rows = json.loads(S._get(LIST_URL.format(page)))
        if not rows:
            break
        for row in rows:
            sym, name = row["symbol"], row["name"]
            if re.fullmatch(r"(sh(600|601|603|605|688)|sz(000|001|002|003|300|301))\d{3}", sym):
                if "ST" not in name.upper() and "退" not in name:
                    names[sym] = name
        if len(rows) < 100:
            break
    if len(names) < 4500:
        raise RuntimeError(f"股票池不完整，共 {len(names)} 只")
    return names


def factors(sym, cut):
    path = CACHE / (sym + ".json")
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf8"))
        if cached["cut"] == cut:
            return cached["rows"]
    body = S._get(f"https://finance.sina.com.cn/realstock/company/{sym}/qfq.js")
    key, _, value = body.partition("=")
    if key.strip() != "var " + sym + "qfq":
        raise ValueError("factor symbol mismatch")
    info, _ = json.JSONDecoder().raw_decode(value.lstrip())
    rows = info["data"]
    if not rows or len(rows) != int(info["total"]):
        raise ValueError("incomplete factors")
    f = np.array([float(r["f"]) for r in rows])
    days = pd.to_datetime([r["d"] for r in rows])
    if days.has_duplicates or days.hasnans or not np.isfinite(f).all() or min(f) <= 0:
        raise ValueError("invalid factors")
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False, mode="w") as tmp:
        json.dump(dict(cut=cut, rows=rows), tmp)
    os.replace(tmp.name, path)
    return rows


def prepare(sym, cut):
    path = KDATA / "parquet/day/none" / sym[:2].upper() / (sym[2:] + ".parquet")
    cols = ["datetime", "open", "high", "low", "close", "volume"]
    raw = pd.read_parquet(path, columns=cols).rename(columns={"datetime": "day"})
    raw["day"] = pd.to_datetime(raw.day).dt.normalize()
    raw = raw.loc[raw.day <= pd.Timestamp(cut)].sort_values("day")
    if raw.day.duplicated().any():
        raise ValueError("duplicate dates")
    raw = raw.loc[raw.volume > 0].copy()
    if len(raw) < 200:
        return None
    prices = raw[cols[1:]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or prices.min() <= 0:
        raise ValueError("invalid bars")
    fac = factors(sym, cut)
    # Use the same adjustment routine as the original Sina pickle reader.
    df = S.qfq_df(raw, fac)
    # A later corporate action may already be included in today's factor file.
    # Rebase every price by the same scalar, preserving all historical ratios.
    scale = raw.close.iloc[-1] / df.close.iloc[-1]
    if not np.isclose(scale, 1, rtol=1e-12):
        df[cols[1:5]] *= scale
    return df


def run(names, cut, out):
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as data:
        scan(names, cut, out, Path(data))


def scan(names, cut, out, data):
    def worker(sym):
        try:
            df = prepare(sym, cut)
            if df is None:
                return "short"
            df.to_parquet(data / (sym + ".parquet"), index=False)
            return str(df.date.iloc[-1].date())
        except Exception as exc:
            return "error: " + str(exc)[:180]

    status = {}
    with ThreadPoolExecutor(12) as pool:
        for i, (sym, result) in enumerate(zip(names, pool.map(worker, names)), 1):
            status[sym] = result
            if i % 250 == 0:
                print("kdata + qfq", i, "/", len(names), flush=True)
    (out / "coverage.json").write_text(json.dumps(status, indent=1), encoding="utf8")
    current = {s: names[s] for s, d in status.items() if d == cut}
    fail = [s for s, d in status.items() if d.startswith("error")]
    print("截止", cut, "有效", len(current), "失败", len(fail), flush=True)
    if len(current) < .90 * len(names) or len(fail) > .02 * len(names):
        raise RuntimeError(f"覆盖不足，停止发布。详见 {out / 'coverage.json'}")
    meta = dict(names=current, pool=len(names), fail=fail)
    (out / "input.json").write_text(json.dumps(meta), encoding="utf8")
    env = dict(os.environ, PULLBACK_RUN=str(out), PULLBACK_BARS=str(data), PYTHONUTF8="1")
    for script, args in [("daily_scan.py", ["--no-update", "--date", cut]),
                         ("build_report.py", [cut]),
                         ("platform_stand_follow.py", ["--run", str(out), "--bars", str(data)]),
                         ("ledger_sync.py", ["--run", str(out), "--bars", str(data)])]:
        subprocess.run([sys.executable, "-B", str(HERE / script), *args], check=True, env=env)
    report = out / "report.html"
    report_html = report.read_text(encoding="utf8")
    if "data:image/png" not in report_html:
        raise RuntimeError("报告缺少市场图")
    if "PSF_V2_HTML_START" not in report_html:
        raise RuntimeError("报告缺少平台突破后站稳跟随额外节")
    print("报告", report, flush=True)


def main():
    cal = json.loads((KDATA / "_calendar.json").read_text(encoding="utf8"))
    intraday = os.environ.get("PULLBACK_INTRADAY") == "1" or datetime.now().hour < 15
    if intraday:
        today = date.today().isoformat()
        prev = [d for d in cal.get("dates", []) if d < today]
        if not prev:
            raise RuntimeError("交易日历中没有早于今天的交易日")
        cut = max(prev)
    else:
        cut = cal["last"]
    if date.fromisoformat(cal["built_at"][:10]) != date.today() or cut > date.today().isoformat():
        raise RuntimeError("交易日历未刷新，请检查 kdata 更新日志")
    out = RUNS / (cut + datetime.now().strftime("_%Y%m%d_%H%M%S"))
    out.mkdir(parents=True)
    print(("盘中模式：目标上一交易日" if intraday else "收盘模式：目标最近交易日"), cut, flush=True)
    print("运行目录", out, flush=True)
    run(universe(), cut, out)


if __name__ == "__main__":
    main()
