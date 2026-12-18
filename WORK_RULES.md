# 唯一工作目录 · 重大修改准则（定死，2026-11-09）

> 本文件是本项目**唯一的目录与变更规矩**，优先级高于任何历史 README、交接说明与归档报告。
> 新会话 / 新任务先读 `C:\Users\003905\WorkBuddy\Claw\.workbuddy\memory\MEMORY.md`，再读本文件。

## 0. 定死：三个目录，三种角色

| 目录 | 角色 | 允许 | 禁止 |
| --- | --- | --- | --- |
| **A** `E:\00_programing\A股数据\research\pullback_strength` | **唯一工作目录** | 全部编辑、运行、重算、产出、每日一键 | — |
| **B** `E:\00_programing\A股回踩压缩策略研究_20261107` | 只读归档 + 备份 + 过程审计 | 追加 `PROCESS_AUDIT.md`、写入 `backups\` 快照 | **改代码、跑脚本、把 B 当运行目录、以 B 为源覆盖 A** |
| `C:\Users\003905\WorkBuddy\Claw` | 交付展示区 | 每日 Word 同步副本、训练器、交接快照、项目记忆 | 放研究脚本、放数据本体 |

- A 是唯一可写的代码与结论来源；B 里的 `src\` 是 11/7 历史副本（最高 d42，**没有 d50–d57**），不是当前版本。
- B 里的 `AUDIT.md` / `FULL_AUDIT_20261107.md` / `audit_20261107\` / `AUDIT_RESPONSE_20261108.md` 是**审计证据链**；`REPORT.md` / `README.md` 是历史报告。`+0.94R/笔`、`3.70x`、`−14.4%`、「无过拟合」等断言已被 11/8 审计回应撤回，**不得作为现行结论引用**。
- **现行结论只读 `A\00_fix\RESULT.md`**。
- B 里的快照只允许经 §5 的 `--restore` 单向回写 A，且必须留痕。

## 1. 什么算「重大修改」（命中任一条即走本准则）

1. **信号口径**：价格坐标 `adj`、首破锚点、真回踩、3–5% 窄止损、7 条件任一阈值、`strict` 定义。
2. **默认信号池与名单**：2,181 笔严格信号、候选筛选/排序、Word 列示数量、**把任何标签（含 v1/v2 前置结构）升成硬过滤**。
3. **题库与训练器**：默认题库分布、pre/post 切分、`preStruct`、final/shape/platform 三模式。
4. **每日流程**：`d57` 的 CUT 检测、扫描窗口、同步目标、`run_daily_watch.cmd`、`run_all_after_close.cmd`、`d60` 的 60min 体检/补抓、`DAILY_WATCH.md`。
5. **代码结构**：新增/删除 `src\d5x_*.py` / `src\d6x_*.py`，改 `d50`（扫描）或 `d52`（Word）。
6. **交付物**：覆盖/删除 `.docx` / `.parquet` / `.json` 结论文件，动 `00_fix\` 既有产出。
7. **数据层**：动 `kdata\parquet\day\none\`、`01_data\`、`kdata定时更新.cmd`。
8. 任何会改变 `RESULT.md` 数字或 11/9 名单的改动。

不算重大（可随手改，但当日日志留一行）：绘图配色、文案措辞、简称缓存、README 排版、日志格式。

## 2. 改之前：三件必做

1. **改前快照**
   ```cmd
   "C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe" E:\00_programing\A股数据\research\pullback_strength\src\d58_snapshot.py --tag <主题> --note "改前状态：…"
   ```
   产出 `B\backups\<YYYYMMDD-HHMM_主题>\`（含 `manifest.json`），并在 `B\PROCESS_AUDIT.md` 追加一条。
2. **代价表**：写清改前/改后四个数字 —— 严格信号笔数、20 日 ≥10% 命中率、移动止盈 R、11/9 名单（85 候选 / 12 列示 / 完全确认 0）；样本砍多少必须写。
3. **等一句话确认**：凡涉及 §1 第 1、2、8 条（默认口径 / 硬过滤 / 结论数字），**必须先给代价表并等用户明确同意**。用户没点头，只允许做只读标签或可切换模式。

## 3. 改之后：验收基线（全绿才算完成）

| 检查 | 通过标准 |
| --- | --- |
| 口径核对 | `d57_daily_watch.py --as-of 2026-11-09 --verify` → 85/85、`mismatch_n=0`（CUT 不再是 2026-11-06 时该项自动 skip，改以端到端 0 错误 + 候选清单人工复核为准） |
| 端到端 | 有效股票 4,917 / 85 候选 / 完全确认 0 / 错误 0；Word 17 entries、12 图、`zip_ok=True` |
| 训练器 | `make_web.py` 720 题（240/240/240）、`validate.py` 33/33、`smoke.js` 42/42 |
| 语法 | `d50` 至最新脚本 `py_compile` 全通过 |
| Word | zip/XML 无 `%%` / `%s` / `nan`，边界与免责段完整 |
| 数字 | 与代价表一致；不一致必须写明原因，**不许静默改口径** |
| 60min | `d60_hour_check.py` → 活跃缺口 0、抽样 120 只最后一天 4 根 bar / 无重复、`00_fix\hour_check.json` 生成 |

改完再跑一次 `--tag <主题>_改后` 快照，并在 `PROCESS_AUDIT.md` 补齐「验收结果 / 代价表 / 回滚位置」。

## 4. 过程审计：`B\PROCESS_AUDIT.md`

- **追加式，永不覆盖**；每条记录固定 9 个字段：时间 / 触发类型 / 改动文件 / 理由 / 代价表 / 改前快照 / 改后快照 / 验收结果 / 确认人。
- 首节为历史补记（11/7 归档 → 11/8 审计 → d50 修复 → 11/9 每日一键），之后每次重大修改一条。
- 审计结论与过程**不进盘感模拟器应用**（用户铁律）；应用只修背后的数据。

## 5. 回滚（唯一合法的 B→A 写入）

```cmd
python E:\00_programing\A股数据\research\pullback_strength\src\d58_snapshot.py --list
python E:\00_programing\A股数据\research\pullback_strength\src\d58_snapshot.py --restore "<B\backups\某次快照的完整路径>" --yes
```

`--restore` 会先自动做一次 `pre_restore_*` 快照，再按 `manifest.json` 逐文件写回 A，并追加审计记录；**回滚后必须重跑 §3 全部验收**。禁止手工从 B 拖文件覆盖 A。

## 6. 备份范围与保留

- 默认备份：`src\*.py`；A 根目录 `*.md` / `*.cmd`；`00_fix\*.md` / `*.json` / `*.jsonl` / `*.parquet` / `*.log`；`names_cache.json`。`*.jsonl` 是 `d59` 的 HFQ 同步日志（数据层回滚依据，必须留档）。`--with-word` 额外带最新一份每日 Word。
- **不备份**：`01_data\`（520 MiB）、`kdata\`、`02_build\`、`05_breakout_setup\`、`case_kline\`、`figs\*.png`、`*.pyc`、zip。数据本体由用户本地更新流程维护，不由本机制复制。
- 每次重大修改一份，旧快照**不删不覆盖**；`manifest.json` 记每个文件的相对路径、size、md5。

## 7. 禁止事项（沿用项目铁律）

- 不擅自改默认口径；不做账户 B/S、订单队列、可售数量 / T+1、公司行动全表、板块强弱 2×2、walk-forward 全套、实盘净值、凯利仓位。
- **60 分钟数据（2026-11-10 11:14 用户授权变更）**：原「不主动补 60min」禁令解除。60min 现由 kdata 的 `--freq hour` + `A\src\d60_hour_check.py`（体检 / 定向补抓 / `00_fix\hour_check.json`）纳入 `run_all_after_close.cmd` 的 step 2/3；**仍不修改 `kdata定时更新.cmd` 本身**、不加 `--adjust hfq`、不改信号口径（Word 与现行结论只用日线，60min 失败只警告不阻断）。文档 MD 优先，不用 PDF。
- 科学计算只用 `C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe`（默认 python 无 pandas）。
- 案例不能是「大涨后 A 杀崩盘」（603499 / 600759）；**现有 docx 候选都值得观察，不许用新定义筛掉它们**。

---

本准则由用户 2026-11-09 22:14 指示「定死唯一工作目录 A，过程审计和重要文件备份到 B，建立重大修改的准则」而建立。
修改本准则本身也属重大修改，需走 §2–§3。
