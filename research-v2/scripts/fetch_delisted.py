#!/usr/bin/env python3
"""Fetch delisted + current-ST A-share histories from Sina (same caliber as
fetch_data.py: raw unadjusted daily bars + qfq factors).

Delisted discovery: enumerate all plausible SH/SZ code ranges, batch-query
Sina quotes (hq.sinajs.cn); codes returning a name but absent from the
current hs_a list (_list.json) are delisted/paused names Sina still knows.
Checkpointed per stock in data_delisted/. Resumable."""
import json, os, pickle, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "data_delisted")
os.makedirs(OUT, exist_ok=True)
HDR = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}

def get(url, enc="utf-8", tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=HDR)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode(enc, "ignore")
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1.5 * (i + 1))

def code_universe():
    syms = []
    for lo, hi in [(600000, 606000), (688000, 690000)]:
        syms += [f"sh{c:06d}" for c in range(lo, hi)]
    for lo, hi in [(0, 4000), (300000, 303000)]:
        syms += [f"sz{c:06d}" for c in range(lo, hi)]
    return syms

def probe(syms):
    """Batch quote probe; returns {sym: name} for codes Sina knows."""
    known = {}
    B = 200
    for i in range(0, len(syms), B):
        batch = syms[i:i + B]
        txt = get("https://hq.sinajs.cn/list=" + ",".join(batch), enc="gbk")
        for m in re.finditer(r'hq_str_(\w+)="([^",]*)', txt):
            if m.group(2).strip():
                known[m.group(1)] = m.group(2).strip()
        if (i // B) % 10 == 0:
            print("probe", i, "known", len(known), flush=True)
        time.sleep(0.3)
    return known

def fetch_one(sym):
    path = os.path.join(OUT, sym + ".pkl")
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
    return sym, len(kl) if kl else 0

def main():
    rows = json.load(open(os.path.join(DATA, "_list.json")))
    current = {r["symbol"]: r["name"] for r in rows}
    have = {f[:-4] for f in os.listdir(DATA) if f.endswith(".pkl")}
    # current ST/退 names in hs_a list but excluded from data/ (SH/SZ only)
    st = {r["symbol"]: r["name"] for r in rows
          if r["symbol"][:2] in ("sh", "sz")
          and ("ST" in r["name"].upper() or "退" in r["name"])
          and r["symbol"] not in have}
    print("current ST excluded:", len(st), flush=True)

    cache = os.path.join(OUT, "_probe.json")
    if os.path.exists(cache):
        known = json.load(open(cache))
    else:
        known = probe(code_universe())
        json.dump(known, open(cache, "w"), ensure_ascii=False)
    print("sina-known codes:", len(known), flush=True)
    delisted = {s: n for s, n in known.items()
                if s not in current and s not in have}
    print("delisted candidates (not in current list):", len(delisted), flush=True)
    json.dump({"st": st, "delisted": delisted},
              open(os.path.join(OUT, "_universe.json"), "w"), ensure_ascii=False)

    todo = sorted(set(st) | set(delisted))
    print("fetch todo:", len(todo), flush=True)
    done = fail = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_one, s): s for s in todo}
        for fut in as_completed(futs):
            try:
                sym, n = fut.result(); done += 1
                if isinstance(n, int) and n == 0:
                    print("EMPTY", sym, flush=True)
            except Exception as e:
                fail += 1
                print("FAIL", futs[fut], str(e)[:120], flush=True)
            if done % 100 == 0:
                print(done, "done", fail, "fail", flush=True)
    print("ALL", done, fail, flush=True)

if __name__ == "__main__":
    main()
