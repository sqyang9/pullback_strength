# `systematic_k2/repro_data` 轻量复现数据包说明

本目录包含口径二 ETF 核心引擎的最小独立复现数据集，使第三方克隆仓库后无需本地 `kdata` 行情库即可在数秒内复现 [reproduce_k2.py](../reproduce_k2.py) 中的全部净值、回撤、换手、费用敏感性与圆周平移置换检验结果。

| 文件 | 口径说明 |
|---|---|
| `market_breadth_history.csv` | 全 A 每日等权指数（`idx`）、等权日收益（`ret`）与全 A 站上 MA60 占比（`breadth60`），来源：本地 `kdata` + 新浪前复权日线汇总（2009–2026） |
| `etf_510500.csv` | 中证500ETF（`SH510500`）日线 OHLC，已对 `2015-04-15` 份额拆分（`raw_ratio=3.6112`）做历史前复权平滑 |
| `etf_512100.csv` | 中证1000ETF（`SH512100`）日线 OHLC，已对 `2022-09-05` 份额拆分（`raw_ratio=2.7475`）做历史前复权平滑 |
| `etf_510300.csv` | 沪深300ETF（`SH510300`）日线 OHLC（基准对照） |

> 复现命令：`python -X utf8 -B systematic_k2/reproduce_k2.py`
