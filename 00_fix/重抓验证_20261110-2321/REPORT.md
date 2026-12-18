# 收盘全量重抓 · 全链路验证报告

- 运行时间：`2026-11-10 23:31:47`
- 入口：`A\run_refetch_verify.cmd` → `src\d61_refetch_verify.py`
- 运行目录：E:\00_programing\A股数据\research\pullback_strength\00_fix\重抓验证_20261110-2321
- 总判定：**全绿**（FAIL 0 / WARN 1）

## 0. 一句话结论

真实收盘数据 kdata 全量更新（CUT 11-09→11-10）后，60min 体检 → d59 HFQ 对齐 → 每日 Word → §3 验收全部跑通，FAIL 0 / WARN 1；历史价格坐标指纹 identical（4,950 只 / 0 处不一致），11-06 等价重扫 85/85、0 偏差，2,181 笔结论与默认口径未受影响。**东财 fqt=2 真实后复权全量重抓本机走不通**（900 只样本里成功 8 / 失败 892），已回滚并跳过，详见 §8；本次 Word 基于现行 d59 合成行机制，数据层完整。

## 1. 分步结果

| 步骤 | 内容 | 退出码 | 耗时 | 判定 | 关键指标 |
| --- | --- | --- | --- | --- | --- |
| 1/11 | 改前快照 | 0 | 1.5s | **PASS** | B\backups\20261110-2321_20261110-2321_收盘重抓验证_改前 |
| 2/11 | HFQ 本体备份 | 0 | 16.1s | **PASS** | 5383 个文件 -> E:\00_programing\A股回踩压缩策略研究_20261107\backups\20261110-2321_HFQ改前 |
| 3/11 | 改前基线 | 0 | 111.1s | **PASS** | CUT=2026-11-10 覆盖=0.9378 / HFQ 5383 只 / 指纹 4950 只 / 等价重扫 85 候选 / 核对 85 / 偏差 0 |
| 4/11 | kdata 更新 | 0 | 113.8s | **PASS** | 退出码 0；日志 04_kdata.log |
| 5/11 | d02 全量重抓 | 0 | 0s | **SKIP** | 用户指定 --skip-hfq-refetch |
| 6/11 | 60min 体检 | 0 | 7.8s | **PASS** | CUT=2026-11-10 / hour 到 CUT 5213 只 / 活跃缺口 0 / 抽样异常 0 / verdict=0 |
| 7/11 | HFQ 对齐 | 0 | 168.2s | **PASS** | raw=2026-11-10 / hfq=2026-11-09 / 外推写入 4940 个文件 |
| 8/11 | 每日 Word | 0 | 66.7s | **PASS** | 有效 4915 / 候选 99 / 确认 0 / 错误 0 / Word 17 entries 12 图 zip_ok=True |
| 9/11 | 验收基线 | 0 | 1.9s | **PASS** | 7/7 项通过 |
| 10/11 | 改前后对比 | 0 | 105.7s | **PASS** | adj identical / 名单偏差 0 / CUT 2026-11-10→2026-11-10 |

## 2. 代价表（改前 / 改后，样本砍 0）

| 指标 | 改前 | 改后 | 说明 |
| --- | --- | --- | --- |
| 严格信号笔数 | 2181 | 2181 | 本次未重算 d51，结论文件未动 |
| 20日≥10% 命中率 | 0.4232 | 0.4232 | 同上 |
| 移动止盈 R | 0.1202 | 0.1202 | 同上 |
| 11-9 名单 | 85 候选 / 12 列示 / 0 完全确认 | 同左 | 等价重扫 0 偏差才成立 |
| CUT | 2026-11-10 | 2026-11-10 | 第二次运行为幂等；CUT 已在 22:19 首次运行由 11-09 推进到 11-10（见 §8），非数据源缺失 |

## 3. 数据层关键证据

- 价格坐标指纹（截到 2026-11-06）：改前 4950 只 → 改后 4950 只，差异 **0 只**
- 11-06 等价重扫：改前 85 候选 / 核对 85 / 偏差 0；改后 85 候选 / 核对 85 / 偏差 0
- d02 重抓：本次 `--skip-hfq-refetch` 未执行；22:19 首次真实重抓实测（900 只样本里成功 8 / 失败 892）见 §8，已完整回滚
- HFQ 文件数：5383 → 5383；d59：raw=2026-11-10 / hfq=2026-11-09 / 外推写入 4940 个文件
- 60min：{'cut': '2026-11-10', 'hour_at_cut': 5213, 'active_gap': 0, 'sample_bad_last': 0, 'verdict': 0}
- 每日 Word：有效 4915 / 候选 99 / 确认 0 / 错误 0 / 17 entries / 12 图 / zip_ok=True

## 4. 问题清单

无 FAIL。

1. WARN kdata 更新后 CUT 未推进（2026-11-10），数据源可能尚未出当日收盘日线 —— **误报**：本次是 23:21 第二次运行；22:19 首次运行已把 CUT 从 11-09 推到 11-10（day/week 各新增 5,214 行、hour 新增 20,856 行），第二次 kdata 幂等（已最新 5,214、只需联网 6 只、新增 0 行），故前后 CUT 相同。当日收盘日线齐备。

- INFO 11-06 等价重扫 85/85、0 偏差，口径核对通过

## 5. 验收基线（§3）

| 检查 | 结果 | 明细 |
| --- | --- | --- |
| d50–d61 py_compile | PASS | 12 个脚本 / 失败 0 |
| 题库 720 题 | PASS | rc=0，含 720 题=True |
| validate.py 33/33 | PASS | rc=0，通过 33 项 / 失败 0 项 / FAIL 行 0 |
| smoke.js 42/42 | PASS | rc=0，42/42 |
| Word zip/XML/图/免责段 | PASS | zip=True 图=12 坏串=[] 边界=True |
| 60min 活跃缺口 0 / 抽检合格 | PASS | gap=0 sample_bad=0 dup=0 verdict=0 |
| 代价表四数字不变 | PASS | 2181 笔 / 0.4232 / R 0.1202 / 85 候选·0 确认 |

## 6. 回滚（唯一合法路径）

1. 代码 / 结论 / 产出文件：
   ```cmd
   "C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe" "E:\00_programing\A股数据\research\pullback_strength\src\d58_snapshot.py" --restore "E:\00_programing\A股回踩压缩策略研究_20261107\backups\20261110-2321_20261110-2321_收盘重抓验证_改前" --yes
   ```
   `--restore` 会先自动做一次 pre_restore 保护快照，再按 manifest 逐文件写回 A。
2. 本次 d59 外推写入了 4940 个文件，可先撤销最后一次同步：
   ```cmd
   "C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe" "E:\00_programing\A股数据\research\pullback_strength\src\d59_sync_hfq.py" --rollback --yes
   ```
3. **HFQ 数据本体（d58 不备份，只能用下面这份）**：
   ```cmd
   "C:\Users\003905\AppData\Local\Programs\Python\Python312\python.exe" -c "import shutil;shutil.copytree(r'E:\00_programing\A股回踩压缩策略研究_20261107\backups\20261110-2321_HFQ改前\stock_hfq', r'E:\00_programing\A股数据\research\pullback_strength\01_data\stock_hfq', dirs_exist_ok=True)"
   ```
   备份位置：`E:\00_programing\A股回踩压缩策略研究_20261107\backups\20261110-2321_HFQ改前`

## 7. 边界

- 本次只重抓数据并做只读验证：不改默认口径、不重算 d51、不重建题库、不把任何标签升成硬过滤；样本砍 0。
- 默认 `--no-copy`，Claw 根目录那份手工编辑的 Word 未被覆盖。
- 若历史价格坐标出现 DIFF，说明东财真实后复权与 d59 合成行的历史因子不一致，需要用户明确拍板后才可重算结论，本报告不擅自改 RESULT.md。
- 日志：`E:\00_programing\A股数据\research\pullback_strength\00_fix\重抓验证_20261110-2321\logs`

## 8. 第一次完整运行（22:19）的真实重抓实测记录

- **启动**：22:19:18 用完整入口 `d61_refetch_verify.py --workers 12 --no-open` 真实跑。改前快照、HFQ 本体备份 `backups\20261110-2219_HFQ改前`（5,383 个文件）均 PASS；改前基线 CUT=2026-11-09 / 指纹 4,950 只 / 11-06 等价重扫 85 候选 0 偏差。
- **kdata 全量更新（PASS，3,077s）**：day 5,220 只新增 5,214 行、week 新增 5,214 行、hour 新增 20,856 行；stocks / indices / etfs 三类全部完成，网络错误 0，交叉校验价格与量 0 不一致。CUT 由 11-09 推进到 **11-10**。
- **d02 东财 fqt=2 全量重抓（FAIL，未跑完）**：目标 5,385 只；进度 300 只时成功 8 / 失败 292，600 只时成功 8 / 失败 592，900 只时成功 8 / 失败 892；kdata 的源探测同时报 `eastmoney: RemoteDisconnected`。判定该链路本机不可用，继续空跑还要约 40 分钟且必然触发 `ok_n < 5000` 闸门、跳过 Word，因此 23:20 主动终止。
- **数据回滚**：终止后核对 `hfq_manifest.csv`（5,384 行）与 `hfq_failed.csv`（3 行）均未被 d02 改写（d02 只在结束时写 manifest），但成功写入的 8 个 HFQ 文件可能已被真实后复权覆盖 → 从 `backups\20261110-2219_HFQ改前` 用 `copytree(..., dirs_exist_ok=True)` 完整恢复 5,383 个 parquet 与两个 csv，确认文件数 5,383。
- **23:21 第二次运行**：`--skip-hfq-refetch --workers 12 --no-open`，本报告即该次产出。kdata 幂等 113.8s；d60 CUT 11-10 / hour 到 CUT 5,213 只 / 活跃缺口 0 / 抽样 120 只异常 0；d59 把 HFQ 从 11-09 外推到 11-10，写入 4,940 个文件，`--verify-adj` 全市场 **identical（4,950 只 / 0 处不一致）**；d57 出 11-11 看盘日 Word（4,915 只有效 / 99 候选 / 完全确认 0 / 0 错误 / 17 entries / 12 图 / zip_ok）；§3 验收 7/7。
- **结论**：现行数据链路不依赖东财后复权接口，d59「无公司行动外推」机制可完整对齐 CUT，历史价格坐标零漂移，2,181 笔结论与 85/85 名单未受影响。`d02_fetch_adjust.py` 全量重抓保持**未决**：需东财接口恢复本机可用 + 用户明确拍板，且须重新走改前快照 / HFQ 本体备份 / 代价表。
- **Word 交付**：`C:\Users\003905\WorkBuddy\Claw\2026-11-11_关注标的.docx`（2,192,452 bytes / 12 图 / zip+XML+免责段校验通过）；Claw 根目录 `2026-11-10_关注标的.docx`（01:01 手工版）未动。
