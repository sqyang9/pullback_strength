"""东财板块与成分采集：板块列表 -> 成分股 -> 板块指数日线。

产出（01_data/）：
  sector_list.csv        板块代码/名称/层级/成分数
  sector_members.parquet 板块-成分映射
  sector_index.parquet   板块指数日线
"""
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"E:\00_programing\A股数据\research\pullback_strength"
OUT = os.path.join(ROOT, "01_data")
os.makedirs(OUT, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
CLIST = "https://push2.eastmoney.com/api/qt/clist/get"
KHIS = "https://push2his.eastmoney.com/api/qt/stock/kline/get"


def fetch_json(url, retry=4, timeout=25):
    last = None
    for i in range(retry):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.2 * (i + 1))
    print(f"  [FAIL] {url[:90]} :: {last}", flush=True)
    return None


def fetch_board_list():
    rows = []
    page = 1
    while True:
        url = (f"{CLIST}?pn={page}&pz=100&po=1&np=1&fltt=2&invt=2&fid=f12"
               f"&fs=m:90+t:2&fields=f12,f14")
        d = fetch_json(url)
        if not d or not d.get("data") or not d["data"].get("diff"):
            break
        diff = d["data"]["diff"]
        rows.extend(diff)
        total = d["data"]["total"]
        print(f"  板块列表 第{page}页 +{len(diff)} (累计 {len(rows)}/{total})", flush=True)
        if len(rows) >= total or len(diff) < 100:
            break
        page += 1
        time.sleep(0.2)
    return rows


def level_of(name):
    """按申万式后缀判定层级：Ⅲ > Ⅱ > Ⅰ(无后缀)。"""
    if name.endswith("Ⅲ"):
        return "L3"
    if name.endswith("Ⅱ"):
        return "L2"
    return "L1"


def strip_level(name):
    return re.sub(r"[Ⅰ Ⅱ Ⅲ]+$", "", name).strip()


def fetch_members(bk):
    url = (f"{CLIST}?pn=1&pz=600&po=1&np=1&fltt=2&invt=2&fid=f12"
           f"&fs=b:{bk}&fields=f12,f13,f14")
    d = fetch_json(url, retry=3)
    if not d or not d.get("data") or not d["data"].get("diff"):
        return bk, []
    out = []
    for x in d["data"]["diff"]:
        code = str(x.get("f12", ""))
        mkt = int(x.get("f13", 0))
        if len(code) == 6:
            out.append((code, "SH" if mkt == 1 else "SZ", x.get("f14", "")))
    return bk, out


def fetch_index(bk):
    url = (f"{KHIS}?secid=90.{bk}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2=f51,f52,f53,f54,f55,f56,f57&klt=101&fqt=1"
           f"&beg=0&end=20500101&lmt=1000000")
    d = fetch_json(url, retry=3)
    if not d or not d.get("data") or not d["data"].get("klines"):
        return bk, None
    name = d["data"].get("name", "")
    recs = []
    for line in d["data"]["klines"]:
        p = line.split(",")
        if len(p) < 7:
            continue
        recs.append((p[0], float(p[1]), float(p[2]), float(p[3]),
                     float(p[4]), float(p[5]), float(p[6])))
    df = pd.DataFrame(recs, columns=["date", "open", "close", "high", "low",
                                     "volume", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    df["sector"] = bk
    df["sector_name"] = name
    return bk, df


def main():
    t0 = time.time()
    print("[1/3] 拉取行业板块列表 ...", flush=True)
    boards = fetch_board_list()
    seen = {}
    for b in boards:
        code, name = b.get("f12"), b.get("f14")
        if code and name and code.startswith("BK"):
            seen[code] = name.strip()
    print(f"  去重后板块数: {len(seen)}", flush=True)

    lv = {c: level_of(n) for c, n in seen.items()}
    from collections import Counter
    print("  层级分布:", dict(Counter(lv.values())), flush=True)

    print("[2/3] 拉取板块成分股 ...", flush=True)
    members = []
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_members, c): c for c in seen}
        for f in as_completed(futs):
            bk, rows = f.result()
            for code, mkt, nm in rows:
                members.append((bk, seen[bk], code, mkt, nm))
            done += 1
            if done % 80 == 0:
                print(f"  成分 {done}/{len(seen)}", flush=True)
            time.sleep(0.02)

    mdf = pd.DataFrame(members, columns=["sector", "sector_name", "code",
                                         "market", "stock_name"])
    mdf = mdf.drop_duplicates(["sector", "code"])
    print(f"  成分记录 {len(mdf)}，覆盖股票 {mdf.code.nunique()} 只", flush=True)

    print("[3/3] 拉取板块指数日线 ...", flush=True)
    idx_frames = []
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_index, c): c for c in seen}
        for f in as_completed(futs):
            bk, df = f.result()
            if df is not None and len(df):
                idx_frames.append(df)
            done += 1
            if done % 80 == 0:
                print(f"  指数 {done}/{len(seen)}", flush=True)
            time.sleep(0.02)

    idf = pd.concat(idx_frames, ignore_index=True) if idx_frames else pd.DataFrame()

    stat = (mdf.groupby("sector").size().rename("n_members").reset_index())
    sdf = pd.DataFrame([{"sector": c, "sector_name": n,
                         "level": lv[c], "base": strip_level(n)}
                        for c, n in seen.items()])
    sdf = sdf.merge(stat, on="sector", how="left").fillna({"n_members": 0})
    sdf["n_members"] = sdf["n_members"].astype(int)
    sdf = sdf.sort_values(["level", "n_members"], ascending=[True, False])

    sdf.to_csv(os.path.join(OUT, "sector_list.csv"), index=False, encoding="utf-8-sig")
    mdf.to_parquet(os.path.join(OUT, "sector_members.parquet"), index=False)
    idf.to_parquet(os.path.join(OUT, "sector_index.parquet"), index=False)

    print("\n=== 完成 ===")
    print(f"板块 {len(sdf)} 个 | 成分记录 {len(mdf)} | 指数行 {len(idf)}")
    print(f"耗时 {time.time()-t0:.1f}s")
    print("\n各层级板块数（成分>=20）:")
    for lvl in ["L1", "L2", "L3"]:
        sub = sdf[(sdf.level == lvl) & (sdf.n_members >= 20)]
        print(f"  {lvl}: {len(sub)} 个", end="")
        if len(sub):
            print(f" | 成分中位数 {int(sub.n_members.median())}")
        else:
            print()
    if len(idf):
        print(f"\n板块指数时间范围: {idf.date.min().date()} ~ {idf.date.max().date()}")


if __name__ == "__main__":
    main()
