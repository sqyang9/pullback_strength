# pullback_strength · 回踩强度研究

强势板块 × 强势个股 × 回踩形态的 A 股事件研究（event study）。

研究命题：在 T 日收盘后，用 T 日及之前的数据机械判定「板块强 + 个股强 + 回踩形态 = X」，T+1 开盘买入，统计持有 5/10/20/40 日的超额收益分布，检验其是否显著区别于同板块同期等权买入基准。

- 研究设计：[RESEARCH_PLAN.md](RESEARCH_PLAN.md)
- 工作准则（目录角色、重大修改定义、验收基线）：[WORK_RULES.md](WORK_RULES.md)
- 当前结论入口：`00_fix/RESULT.md`，其中 `history_current.txt` 指向的 `history_v4_8m9g7mku/RESULT.md` 为当前复算版本
- 每日盘前观察说明：[DAILY_WATCH.md](DAILY_WATCH.md)

## 目录结构

| 路径 | 内容 |
|---|---|
| `src/` | `d01`–`d58` 研究脚本：数据抓取、复权校验、板块强度、事件识别、收益统计、案例图表、每日观察、快照 |
| `00_fix/` | 修复验收、结论与案例图表、每日观察产出（`每日观察/`、`修复验收/`） |
| `01_data/` | 板块 / 指数 / 复权因子数据（数据文件不入库） |
| `02_build/` | 中间构建产物（数据文件不入库） |
| `03_figures/`、`04_report/` | 图表与结论文本 |
| `05_breakout_setup/` | 突破形态扩展研究 |
| `audit_20261130/`、`audit_20261212/` | 审计脚本与报告 |
| `stability_20261212/` | 稳定性检验阶段脚本、图表、结论摘要（数据文件不入库） |
| `case_kline/` | 案例 K 线图 |
| `research-v2/` | 口径一（主观参考 + 纪律框架）：冻结三形态 + 站稳跟随扫描、前瞻三本账接线（`ledger_sync.py`）、事件/ST 只读核查（`event_risk.py`）、复权漂移/缺报体检（`ops_monitor.py`）、50 笔盲测训练器（`quiz/blind/blind50_trainer.html`） |
| `platform_stand_follow_20261225/` | 平台突破后站稳跟随形态研究与本地 `kdata` 复跑适配 |
| `systematic_k2/` | 口径二（全定量可复用双引擎 `k2_v1.0`）：宏观广度 ETF 引擎 + 精选宽容站稳跟随个股引擎、每日指令卡生成与单测 |
| `eval_20261225/` | 外部诊断实证验证包（ETF 基准、执行摩擦、优化压力测试、过拟合检验、口径二严格样本外架构验证） |
| `logs/` | 运行日志与每日健康体检 JSON/告警文件（不入库） |

## 运行入口（Windows）

- 收盘后双击 `run_all_after_close.cmd`：串联执行 **5 步**——① `kdata` 更新 → ② 60 分钟核验 → ③ 口径一扫描、报告、前瞻三本账同步与事件/ST 核查（`research-v2/local_runs/<截止日>_<运行日期>_<时间>/report.html`）→ ④ 口径二双引擎每日指令卡（`systematic_k2/reports/k2_order_<截止日>.html`）→ ⑤ QFQ 复权漂移快照与缺报体检（`logs/ops_health_<截止日>.json`）。
- `run_k2_daily.cmd`：仅单独运行口径二每日信号与指令卡。
- `run_daily_watch.cmd`：仅用于单独复核老版 Word 名单。
- `run_refetch_verify.cmd`：独立诊断入口（历史基准核对）

运行时依赖本地行情库（`kdata` 等）与本机绝对路径；数据口径、目录约定详见 `RESEARCH_PLAN.md` 与各脚本头部说明。

## 本仓库未包含的内容

为控制仓库体积，以下仅保留在本地工作目录：

- `*.parquet`、`*.npy`、`*.pkl`、`*.csv`（行情数据、中间矩阵、统计明细）
- `*.log`、`*.pyc`、`__pycache__/`

因此 `01_data/`、`02_build/` 在本仓库中为空目录（不显示），复跑脚本前需从本地数据源或按 `RESEARCH_PLAN.md` 重新准备数据。

## 说明

本项目为量化研究记录，仅用于研究与复盘，不构成任何投资建议。
