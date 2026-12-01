# 结果目录

正式测试预测路径示例：`predictions/Shanghai/random/5_shot.xlsx`；zero-shot 使用 `predictions/Shanghai/0_shot.xlsx`。验证集结果另存于 `validation/` 下，避免覆盖测试结果。每个 Excel 对应一个城市、策略和 shot 数，包含样本 ID、真实租金、各 LLM 预测租金列。日志与评价指标独立保存。

## 保存与续跑

`ResultWriter(city, data, shots=0, strategy=None, split="test")` 创建或读取结果表。验证集与测试集独立；同一条件下只创建一张 Excel，列为 `房源编号`、`真实租金`、全部模型名称及正式 Zero-shot 的 `提示词`。`attempts` 保存最终响应原文、Token 用量和配置指纹。

- `pending_ids(model_name)` 返回当前未写入预测的房源编号。
- `write_attempt()` 将有效预测和请求记录一起原子保存；`write_prediction()` 是底层接口。
- 批量运行可使用 `save=False` 暂存，再定期调用 `save()`；未保存的内存结果无法在重启后恢复。
- 一个文件只允许一个写入者；打开 Excel 时可能因文件锁无法保存。失败预测保持空白，已有不同预测值不允许覆盖。
- 已有文件会核对列名、房源集合与真实租金；修改模型列表、Prompt、参数或语言时不要混用旧结果。本阶段只使用中文，未来语言对照需要单独的结果目录。
- 评价按城市输出至 `metrics/<城市>/`。旧预测缺少日志时仍保留原值，评价注明未核验数量。失败日志为 `logs/zero_shot_failures.jsonl`。同一文件由跨进程锁保护，锁文件不提交。

## 正式 Zero-shot 持久化（SQLite + Excel）

- 每条已返回的 API 响应（含失败记录）先事务提交到同目录的 `0_shot.sqlite3`，再更新内存结果。所有请求结束后才导出 Excel，避免阻塞 API 事件循环。
- 即使 Excel 导出被拒绝，已提交的记录仍保留。以相同参数续跑时自动从 SQLite 恢复，并且仅请求尚无有效预测的房源。Excel 内隐藏的 `_journal_ids` 工作表用于避免重复导入 attempts，不要删除或修改。
- SQLite 是实验记录，请与对应 Excel 一起备份，不要单独删除数据库。正式结果 Excel（含恢复表）和 SQLite 主数据库均可提交；请在实验完全停止后核对并提交，避免上传运行中的数据库或临时事务文件。如果更改实验数据、提示词或配置，请使用独立结果目录。
- 旧版本留下的 `tmp*.xlsx` 不会被自动删除或覆盖，也不会被自动导入。升级前先备份并按房源 ID、模型列、配置指纹核对旧恢复表；不要按文件修改时间盲目覆盖。
- 独立使用 `ResultWriter` 的旧接口仍保留立即写 Excel 的行为；正式执行器启用 `journal=True`。

### 旧版临时表恢复

在首次运行新版本（创建 SQLite）前，关闭实验并在仓库根目录执行 `python -m _03_experiments._03_recover_zero_shot --city 北京`。工具读取原表及同目录 `tmp*.xlsx`，核对 ID、真实租金、提示词、配置指纹和预测冲突，只输出 `0_shot.recovered.xlsx`，不修改任何输入。发现冲突时停止，需人工选择结果。核对候选后备份原 `0_shot.xlsx`，再用候选替换，并保留临时文件备份。

### 流式推理

统一客户端以 `stream=True` 请求模型，并设置 `stream_options.include_usage=True`。逐块接收但只拼接正文，不把推理文本当成租金；明确收到正常结束状态后才接受预测。流中途断开且未正常结束时按原策略重试；已正常结束、仅用量尾块中断时保留预测，用量缺失字段留空。模型参数和 Prompt 不变；传输方式从非流式改为流式，论文中需注明切换，旧预测保留，不自动重跑。各厂商的真实接口兼容性需本地验证。
