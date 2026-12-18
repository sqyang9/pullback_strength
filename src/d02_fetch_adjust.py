"""抓取个股后复权日线（fqt=2），供策略研究使用。

为什么用后复权：前复权在长期分红后会出现负价（600000 在 1999 年为 -1.48），
形态识别与均线计算会失效；后复权价格单调可加，收益率与真实一致。

产出：01_data/stock_hfq/<MARKET>/<code>.parquet
     01_data/hfq_manifest.csv
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"E:\00_programing\A股数据\research\pullback_strength"
OUT = os.path.join(ROOT, "01_data")
DST = os.path.join(OUT, "stock_hfq")
os.makedirs(DST, exist_ok=True)

START = "2009-01-01"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
KHIS = "https://push2his.eastmoney.com/api/qt/stock/kline/get"


def fetch(code, market, retry=3, start=START, end="20500101"):
    secid = f"{'1' if market == 'SH' else '0'}.{code}"
    url = (f"{KHIS}?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2=f51,f52,f53,f54,f55,f56,f57&klt=101&fqt=2"
           f"&beg={start.replace('-', '')}&end={end.replace('-', '')}&lmt=1000000")
    for i in range(retry):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=20) as r:
                d = json.loads(r.read().decode("utf-8"))
            payload = d.get("data") or {}
            if str(payload.get("code")) != code:
                return code, market, None, "wrong_or_missing_code"
            kl = payload.get("klines")
            if not kl:
                return code, market, None, "empty"
            rows = []
            for line in kl:
                p = line.split(",")
                if len(p) < 7:
                    continue
                rows.append((p[0], float(p[1]), float(p[2]), float(p[3]),
                             float(p[4]), float(p[5]) * 100.0, float(p[6])))
            df = pd.DataFrame(rows, columns=["date", "open", "close", "high",
                                             "low", "volume", "amount"])
            df["date"] = pd.to_datetime(df["date"])
            df["symbol"] = code
            df["market"] = market
            for c in ["open", "close", "high", "low", "volume", "amount"]:
                df[c] = df[c].astype("float32")
            return code, market, df, "ok"
        except Exception as e:  # noqa: BLE001
            if i == retry - 1:
                return code, market, None, f"err:{type(e).__name__}"
            time.sleep(1.0 * (i + 1))


def main():
    from verified_hfq import main as sync_verified
    return sync_verified()


if __name__ == "__main__":
    raise SystemExit(main())
