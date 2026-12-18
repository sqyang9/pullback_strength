"""板块去重 + 个股归属映射。

东财板块存在层级重复：白酒Ⅱ 与 白酒Ⅲ 成分集合完全相同，涨幅一字不差。
若不去重，"强势板块"会被同批股票刷屏，个股重复计数。

策略：
  1) 按成分数升序遍历，保留板块；若与已保留板块的 Jaccard > 0.90 则丢弃（视为重复）。
  2) 个股归属：在保留板块中取"成分数最少"的那个（最细分、最贴近该股主业）。

产出：
  01_data/sector_dedup.csv    保留板块清单
  01_data/stock_sector.parquet 个股 -> 主板块
"""
import os
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"E:\00_programing\A股数据\research\pullback_strength"
OUT = os.path.join(ROOT, "01_data")

MIN_MEMBERS = 20
JACCARD = 0.90


def main():
    s = pd.read_csv(os.path.join(OUT, "sector_list.csv"))
    m = pd.read_parquet(os.path.join(OUT, "sector_members.parquet"))
    s = s[s.n_members >= MIN_MEMBERS].copy()
    m = m[m.sector.isin(set(s.sector))]

    sets = {k: set(v) for k, v in m.groupby("sector")["code"].apply(list).items()}
    print(f"候选板块 {len(sets)} 个")

    order = s.sort_values(["n_members", "sector_name"], ascending=[True, True])
    kept, dropped = [], []
    for _, r in order.iterrows():
        bk = r.sector
        A = sets.get(bk, set())
        if not A:
            continue
        dup = None
        for k in kept:
            B = sets[k]
            inter = len(A & B)
            if not inter:
                continue
            j = inter / len(A | B)
            if j > JACCARD:
                dup = (k, j)
                break
        if dup:
            dropped.append((bk, r.sector_name, len(A), dup[0], round(dup[1], 3)))
        else:
            kept.append(bk)

    ks = s[s.sector.isin(kept)].sort_values("n_members", ascending=False)
    ks.to_csv(os.path.join(OUT, "sector_dedup.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(dropped, columns=["sector", "name", "n", "dup_of", "jaccard"]).to_csv(
        os.path.join(OUT, "sector_dropped.csv"), index=False, encoding="utf-8-sig")

    print(f"保留 {len(kept)} 个 | 剔除重复 {len(dropped)} 个")
    if dropped:
        print("\n剔除示例（前 10）:")
        for d in dropped[:10]:
            print(f"  {d[1]:<12} ({d[2]:>3}只) 与 {d[3]} 重复 J={d[4]}")

    # 个股归属：最细分板块（成分数最小）
    mm = m.loc[m.sector.isin(kept), ["code", "market", "stock_name", "sector"]].merge(
        ks[["sector", "sector_name", "n_members"]], on="sector", how="left")
    mm = mm.sort_values(["code", "n_members", "sector_name"])
    own = mm.drop_duplicates("code", keep="first")[
        ["code", "market", "stock_name", "sector", "sector_name", "n_members"]]
    own.to_parquet(os.path.join(OUT, "stock_sector.parquet"), index=False)

    print(f"\n个股归属 {len(own)} 只 | 覆盖板块 {own.sector.nunique()} 个")
    print("每板块归属股数分布:")
    sz = own.groupby("sector_name").size().sort_values(ascending=False)
    print(f"  最大 {sz.iloc[0]} ({sz.index[0]}) | 中位 {int(sz.median())} | "
          f"最小 {sz.iloc[-1]} ({sz.index[-1]})")
    print("  前5:", ", ".join(f"{k}({v})" for k, v in sz.head(5).items()))


if __name__ == "__main__":
    main()
