# 三本账记录层落地说明（2026-12-22）

对应 `audit_docx_response.md` 第六节。**现状：代码已写好并验证，未接进
生产定时任务。**冻结定义、去重顺序、`forward_record.csv`、
`subjective_trades.csv` 均未动（哈希见文末）。

## 三本账各记什么

| 账 | 文件 | 记什么 | 规矩 |
|---|---|---|---|
| 原始信号账 | `quiz/raw_signal_ledger.csv`（新建，仅表头） | T 日收盘满足最终定义的新确认信号：signal_date, code, sym, name, pattern（平台/VCP/trough）, confirm_price, invalid_price, recorded_at, definition_hash | append-only，永不删改；trough T 日即入账不等 T+1；同 (signal_date,code,pattern) 重复入账幂等跳过并报告 |
| 可执行账 | `quiz/executable_ledger.csv`（新建，仅表头） | T+1 起逐笔状态行：可执行 / 放弃（开盘≤失效位）/ 未成交（一字涨停）/ 等待（停牌顺延）/ 取消（停牌等待超 5 日）/ 待核验（开盘价或失效价 NaN/Inf/非正/缺失/无法解析），含 check_date, open_price, invalid_price, reason | 只追加；终局状态（可执行/放弃/未成交/取消）写入后同一信号拒绝再判；等待/待核验非终局可再判；check_date 早于 signal_date 整批拒绝入账 |
| 主观账 | `quiz/subjective_trades.csv`（已有，未动） | endu 主观交易（兰生股份那笔） | 独立记账，不混入前瞻记录 |
| （原样保留） | `quiz/forward_record.csv`（未动，仍空表头） | 可执行口径前瞻记录 | 保持原样；目前没有任何代码写它（靠盘前任务流程人工/代理写入），接线时要一并定死谁写 |

字段映射（scan_result.json → 账本）：平台确认价=E、失效位=pivot P；
trough 确认价=close、失效位=stop（20 日低点）；VCP 确认价=close、
失效位=stop（收缩低点，不是 pivot）。
`definition_hash` = `daily/signals.py` 文件内容的 sha256 全长，
定义若被改动，新入账行的哈希立刻变样，可审计。

代码：`daily/ledger.py`（纯标准库）。主要接口：
`extract_new_signals(res)` 从 scan_result 取 cut 当日新确认并归一化；
`append_raw(signals, recorded_at, definition_hash_value)`；
`pending_executable()` 列待判 T+1 的信号（含已等待天数）；
`classify_executable(open, invalid, suspended=, limit_up_one_word=, wait_days=)`；
`append_executable(rows, ...)`（给 status 或给开盘价自动判定）；
`replay_check(昨日名单, 今日重扫名单)` 输出一致/差异明细：
键集合差异外，共同键还逐字段比对确认价/失效价/锚点日期
（anchor_date/t0_date）/风险宽度（risk_width/width，未给按
(确认价-失效价)/确认价推导）/策略版本
（strategy_version/definition_hash），数值容差 1e-4 吸收
原始账 4 位小数舍入；字段只在一边出现记 `uncompared_fields`
不判不一致（原始账行带 definition_hash、extract 行不带）；
同名单重复键报警。原因分类先占位
「待分类（跳空剔除/数据修正/除权/未知）」。
测试：`daily/test_ledger.py`，合成信号 78 项全过（入账、幂等、
跳空放弃、一字涨停未成交、停牌等待→复牌可执行、终局拒绝再判、
价格异常→待核验、执行日期倒挂整批拒绝、回放键+字段差异报警、
坏行整批拒绝、表头不截断）。

## 今晚接线需要改哪几行（待 endu 一句确认，本次未做）

1. `daily/daily_scan.py` 第 182–183 行 `json.dump(res, ...)` 之后加三行：
   ```python
   import ledger
   new_sigs = ledger.extract_new_signals(res)
   print("ledger raw:", ledger.append_raw(new_sigs))
   ```
   （`import ledger` 放文件头第 13 行 `import signals as S` 旁。）
2. 同一位置加回放校验（昨日名单从原始账读、今日重扫名单用
   `extract_new_signals(res, cut=昨日cut)`，因名单是近 15 日累计）：
   不一致时把 `replay_check` 结果写进报告/日志报警。
3. T+1 可执行判定：接口已备好，但**取 T+1 开盘价/停牌/一字涨停的
   取数代码还没写**——需要新增约 20 行：对 `pending_executable()`
   逐只用 `signals.load_raw/qfq_df` 读已更新的个股数据，取 cut 当日
   K 线开盘价；当日无 K 线判停牌等待（注意与数据未更新到 cut 的
   stale 股票区分，cover.stale 有名单）；一字涨停按
   open=high=low=close 且涨幅达涨跌停判。判定后
   `ledger.append_executable(rows)`。
4. `forward_record.csv` 谁写、取舍列怎么填（新信号先写「待 T+1 判定」、
   跳空放弃时怎么标记），接线时一并定死，避免两本账口径漂移。
5. cron 任务说明同步一句：报告里报当日入账/跳过/回放校验结果。
   （cron 本次未改。）

## 接线后 60 日双账评分怎么读

- **原始信号 R**：原始账全部信号，信号日确认价为基准、按冻结出场规则
  60 日评分——读作「形态本身有没有效」。
- **可执行 R**：只算可执行账里状态=可执行的信号，入场价用 T+1 开盘
  （接线时定死并写进评分脚本）——读作「真能买到的部分还剩多少」。
- **差值** = 原始 R − 可执行 R，即重绘/跳空放弃/一字涨停未成交的损耗；
  放弃/未成交/取消的笔数单独报，不许静默按 0R 混进均值。
- 交叉核对：`forward_record.csv` 笔数应与可执行账「可执行」笔数对得上；
  对不上先查账，不许改账凑数。
- 攒够 50 笔前，双账数字都只是记录完整性证明，不是 edge 证明。

## 什么没做

- 没接线：`daily_scan.py`、`build_report.py`、cron 均未改；今晚 22:00
  扫描仍按旧流程跑，新账不会自动入账，直到 endu 确认接线。
- T+1 开盘/停牌/一字涨停取数代码未写（见上第 3 条）。
- 60 日评分脚本未写（信号还没攒，写了也无数据可验；接线后按上节口径补）。
- 回放差异的原因分类是占位，真出现差异时需人工归类后回填流程。
- 没推 GitHub、没发邮件、没补历史信号进新账（新账从接线日起记，
  历史 778 笔不回填，避免把重扫结果冒充当时记录）。

## 未动证明（2026-12-22 本次工作前后 sha256 一致）

- `daily/signals.py`：`fcf46f824fcc0340e6a6a1482420072316acd2937e7996e0bb7f8207e4e891ed`
- `quiz/forward_record.csv`：`229669d0e7f8db4712aae0c38cdac3a3269ea07f97b9f09f4b1b6156cba130fd`
- `quiz/subjective_trades.csv`：`869e238a70a692524843cf858afaabd4fe4edc43d61fa70ae8b5aa105d2845bf`
- 新账两文件各 1 行（仅表头），2026-12-21 实际扫描新确认 0 只，
  空信号路径实跑：extract=0、append_raw 新增 0、无假行。
