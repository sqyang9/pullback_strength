# 平台突破后站稳跟随：迭代研究（2026-12-25）

> **定位说明：原盘前报告不变，只是额外在关注这种形态。**
> 本目录是口径一（信号参考 / 主观挑选）的迭代研究，不改冻结的平台确认定义，
> 不混主观账 / 前瞻账 / 影子账，不构成买卖指令。样本内迭代，未做前瞻验证；
> 影子记账攒满 30 笔主观挑选后再议是否进 v3，不中途改参。

## 一句话结论

形态叫「平台突破后站稳跟随」，不是回踩确认：突破后横住不破、量能不塌才加分，
回踩 / 缩量 / 波动收缩不加分。名单确实筛出了空间（买点后 20 日摸 +10% 43.8%
vs 同股随机 34.5%，摸 +20% 18.2% vs 11.3%），但钱在右尾（少数大赚拉正总账），
中位不大；窄止损换仓位效率、不换大空间概率（+20% 概率上限约 15–18%，
30–40% 只在目标 +10% 上下时成立）；环境是分水岭，C 级只观察记账。

## 内容索引

| 主题 | 说明 | 脚本 | 数据 |
|---|---|---|---|
| 形态定义 v2（冻结候选） | `platform_morphology_definition.md` | `platform_forming_5pct_panel.py` / `_outcomes.py` / `_analysis.py` / `_charts.py` | `platform_forming_5pct_stats.csv` |
| 形成中 5% 机会（上一版） | `platform_forming_5pct.md` | 同上 | 同上 |
| 买点后 20 日空间（不看止损） | `platform_forward20.md` | `platform_forward20.py` / `platform_forward20_chart.py` | `platform_forward20_stats.csv` / `_curve.csv` / `_meta.csv` |
| 窄止损分档 | `platform_narrow_stop.md` | `platform_narrow_stop.py` / `platform_narrow_stop_chart.py` | `platform_narrow_stop_stats.csv` |
| 窄止损随机 6 例 K 线 | `platform_narrow_cases.md` | `platform_narrow_cases.py` | `platform_narrow_cases.csv` |
| 随机 3 例 K 线（100 日盲看+揭晓） | 见 `platform_random3.csv` | `platform_random3.py` | `platform_random3.csv` |
| 四种退出事先定义与组合消融 | `platform_exit4.md` | `platform_exit4.py` / `platform_exit4_chart.py` | `platform_exit4_stats.csv` / `_cases.csv` |

## 四种退出（事先定义，「不及预期」不靠感觉）

1. **价格止损**：盘中跌破买入价 -8%（最多能承受多少损失，最后一道防线，宽于结构位）。
2. **结构止损**：收盘 ≤ pivot（买入所依据的站稳结构是否破坏）。
3. **时间止损**：第 5 日收盘 ≤0 且 5 日最大涨幅 <3%；或第 10 日收盘 <+2% 且 10 日最大涨幅 <5%
   （预期跟随是否迟迟不发生；放宽版作候选，宁宽勿紧）。
4. **逻辑止损**：前 5 日内连续 2 日收盘 < 买入价 -2%，且从未摸 +3%
   （「突破后站稳跟随」核心假设是否失效）。

价格止损是最后一道防线，其他三种决定是否提前撤退。消融结论：每加一种提前退出，
单笔期望都往下走（+0.60→+0.38R），退出买的是时间、尾部和纪律，不是单笔期望；
+20% 止盈封顶不划算（右尾生意不要封顶）；A 级四种全开 +0.64R，C 级 -0.05R。

## 复现说明

- 脚本按同目录相对路径读数据（`BASE = 脚本所在目录`），把脚本与数据放在同一目录运行。
- 未随仓库推送的大文件（本地生成，不进 Git）：
  - 全市场前复权日线原始数据 `data/*.pkl` 与 `daily/signals.py`（原研究流水线，见 research-v2 分支既有结构）；
  - `platform_forming_panel.csv.gz` / `platform_forming_panel_outcomes.csv.gz`（由 `_panel.py` / `_outcomes.py` 生成）；
  - `platform_forming_5pct_candidate_trades.csv`（9,830 笔冻结 v2 候选，由面板流水线生成）；
  - `platform_forward20_paths.npz`（由 `platform_forward20.py` 生成，窄止损与四种退出脚本读它）。
- PNG 图（定义图、20 日空间图、窄止损图、随机 K 线图、四种退出图）为二进制，
  未随本次快照推送；运行对应 `*_chart.py` / 案例脚本即可在本地重新生成同名 PNG，
  Markdown 中的图片引用指向这些本地生成文件。K 线案例脚本从新浪公开行情重拉未复权价，
  固定随机种子，不挑结果。
- 口径要点：触发日收盘判定、次日开盘进场、无未来函数；摩擦往返 0.30%（20 日空间为毛收益）；
  T+1 后才可退出；收盘类退出按当日收盘价近似（实际次日开盘有滑点，结果偏乐观）；
  价格止损按止损价成交（跳空滑点未计，窄止损实际更差）。

## 与原盘前报告的关系

原盘前报告（三形态：平台均衡档 / VCP 严格档 / trough 长底部 + 三本账）保持不变；
本形态只作为额外关注节加入盘前（推荐/观察名单、四种退出事先定义、环境分级、
20 日空间概率、K 线图），口径一主观挑选，影子记账不混冻结账。
