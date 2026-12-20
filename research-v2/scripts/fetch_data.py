#!/usr/bin/env python3
"""Fetch A-share daily klines (unadjusted) + qfq factors from Sina public API.
Checkpointed per stock as pickle in data/. Resumable."""
import json, os, pickle, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)
HDR = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}

def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=HDR)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "ignore")
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1.5 * (i + 1))

def stock_list():
    cache = os.path.join(DATA, "_list.json")
    if os.path.exists(cache):
        rows=json.load(open(cache))
        if len(rows)>5000:
            return rows
    out = []
    for page in range(1, 80):
        url = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
               f"Market_Center.getHQNodeData?page={page}&num=100&sort=symbol&asc=1&node=hs_a&symbol=&_s_r_a=init")
        rows = json.loads(get(url))
        if not rows:
            break
        out += rows
        json.dump(out, open(cache, "w"))
        print("list page", page, len(out), flush=True)
    json.dump(out, open(cache, "w"))
    return out

KEEP = re.compile(r"^(600|601|603|605|688|000|001|002|003|300|301)")

def fetch_one(sym):
    path = os.path.join(DATA, sym + ".pkl")
    if os.path.exists(path):
        return sym, "cached"
    kurl = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
            f"CN_MarketData.getKLineData?symbol={sym}&scale=240&ma=no&datalen=10000")
    kl = json.loads(get(kurl))
    furl = f"https://finance.sina.com.cn/realstock/company/{sym}/qfq.js"
    txt = get(furl)
    m = re.search(r"\{.*\}", txt, re.S)
    fac = json.loads(m.group(0))["data"] if m else []
    with open(path, "wb") as f:
        pickle.dump({"kline": kl, "factor": fac}, f)
    return sym, len(kl)

def main():
    rows = stock_list()
    syms = []
    for r in rows:
        code, name, sym = r["code"], r["name"], r["symbol"]
        if not KEEP.match(code):
            continue
        if "ST" in name.upper() or "退" in name:
            continue
        syms.append(sym)
    print("universe", len(syms), flush=True)
    done = fail = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(fetch_one, s): s for s in syms}
        for fut in as_completed(futs):
            try:
                fut.result(); done += 1
            except Exception as e:
                fail += 1
                print("FAIL", futs[fut], e, flush=True)
            if done % 500 == 0:
                print(done, "done", fail, "fail", flush=True)
    print("ALL", done, fail, flush=True)

if __name__ == "__main__":
    main()
