# `systematic_k2/repro_data` 轻量复现数据包说明

本目录包含口径二全定量双引擎的最小独立复现数据集，使第三方克隆仓库后无需本地 `kdata` 行情库即可直接运行 [reproduce_k2.py](../reproduce_k2.py) 复现 `README.md` 与执行单中的**全部**统一口径（严格 0% 闲置现金收益）业绩、相关性、换手、费用敏感性与 2,000 次圆周平移检验数字。

| 文件 | 口径说明 |
|---|---|
| `market_breadth_history.csv` | 全 A 每日等权指数（`idx`）、等权日收益（`ret`）与全 A 站上 MA60 占比（`breadth60`），2008–2026 |
| `etf_510500.csv` | 中证500ETF（`SH510500`）日线 OHLC，已对 `2015-04-15` 份额拆分（`raw_ratio=3.6112`）做历史前复权平滑 |
| `etf_512100.csv` | 中证1000ETF（`SH512100`）日线 OHLC，已对 `2022-09-05` 份额拆分（`raw_ratio=2.7475`）做历史前复权平滑 |
| `etf_510300.csv` | 沪深300ETF（`SH510300`）日线 OHLC（基准对照） |
| `s1_stock_sleeve_nav.csv` | 冻结三形态 S1 个股卫星仓（`cap=5`、同行业限 1 只、0% 现金）在正常摩擦（0.30% RT）与悲观摩擦（0.60% RT）下的每日净值与仓位，由 `eval_20261225/k2_step2_architecture_test.py` 基于随库 `research-v2/results/executable_signals.csv` 生成 |

> 复现命令：`python -X utf8 -B systematic_k2/reproduce_k2.py`
