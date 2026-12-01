# LLM Rental Predict

三城房屋月租金预测：比较不同 LLM 在 zero-shot、random few-shot 和 similarity few-shot 条件下的表现。

## 项目约定

- 直接使用已划分的 Excel 数据，不进行清洗或重新划分；训练集仅用于参考样本选择，验证集用于参数确定，测试集用于最终评价。
- 每个城市、样本选择策略和 shot 数对应一个预测 Excel；0-shot 不区分选择策略。
- 每行对应同一个房源，列为样本 ID、真实租金及各模型预测租金（元/月）。不同模型使用相同的参考样本及顺序。
- 评价和绘图独立于 API 调用；失败记录单独保存，缺失预测不填 0。
- 不提交 API 密钥或未经授权的研究数据；本地将数据放入 `_01_data/`。

## 当前状态

已实现楼层规范、数据读取、提示词、API 客户端和结果写入。上海 Zero-shot 已接入正式测试集，待配置密钥后联调。样本选择、其他城市的正式入口、批量评价和绘图仍待实现。

## 编号及运行顺序

- `_01_config.py`：实验配置；`_02_fix_data.py`：生成规范后的数据；`_03_main.py`：统一入口。
- `_01_data/`：原始及规范后的数据；`_02_src/`：按实验流程编号的核心模块；`_03_experiments/`：实验入口；`_04_results/`：输出；`_05_tests/`：测试；`_06_notebooks/`：探索。
- 先运行 `python _02_fix_data.py`，再读取数据。导入示例：`from _02_src._01_data_loader import load_data`。
- 编号前的下划线用于保证 Python 模块名合法。原始 Excel 随仓库保留，生成的规范版数据默认忽略。

## 上海 Zero-shot

在仓库根目录运行以下 PowerShell 命令。已建好 `.venv` 并完成楼层规范时，可直接运行最后两条。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe _02_fix_data.py
.\.venv\Scripts\python.exe _03_main.py --check
.\.venv\Scripts\python.exe -m unittest discover -s _05_tests -p "_*_test_*.py"
```

`--check` 使用原有加载器检查上海 1200/400/400 划分和房源编号，离线构建全部 400 条测试提示词。每条请求复用 `_02_src/_03_prompt_builder.py` 的中文 `build_prompt`，不提供参考房源，只传入白名单字段。请求仅含一条 user 消息，且未配置联网工具。

在仓库根目录的本地 `.env` 填写所需密钥。首次创建可复制 `.env.example`。也可直接设置同名环境变量，环境变量优先。Qwen 默认走百炼中国站华北2（北京），其他地区的 Key 请配对应的 `QWEN_BASE_URL`。

| `--model` | API 模型 ID | 密钥变量 |
| --- | --- | --- |
| `deepseek` | `deepseek-flash` | `DEEPSEEK_API_KEY` |
| `qwen` | `qwen3.8-max` | `QWEN_API_KEY` |
| `glm` | `glm-5.3` | `GLM_API_KEY` |
| `hunyuan` | `hy4` | `HUNYUAN_API_KEY` |
| `gpt` | `gpt-5.6-sol` | `OPENAI_API_KEY` |

配置后可用 `--model deepseek --limit 3` 联调。其他模型替换 `--model` 后的值。`--limit` 接受 1 到 5，按测试集顺序处理仍待预测的房源。联调确认后将 `--limit 3` 改成 `--full` 处理该模型的剩余房源。网络临时错误可能触发额外请求和费用。

结果文件是 `_04_results/predictions/Shanghai/0_shot.xlsx`。主表按编号汇总真实租金和五个模型的预测。`attempts` 表按编号和模型保存每次房源处理的状态、原始答复文本与 API 返回的 token 用量，可用于联调估算。原始文本以 JSON 字符串保存，长文本合并各段后可用 `json.loads` 恢复。成功预测随同原文保存，下次运行会跳过；失败留空，可重跑同一命令。串行运行各模型，运行时请关闭 Excel 或 WPS 中的结果文件。

正式运行可加 `--concurrency 5 --max-retries 0` 并发处理房源，仍由一个写入器逐条保存。默认逐条发送，临时错误最多额外重试三次。正式实验也可设置 `--pause-output-tokens 20000` 等监控阈值：收到超阈值的回复后，会保存当前批次已发出的请求，再停止发起新请求。`--timeout-seconds 180` 可沿用联调时的客户端等待时间。这些选项不改变模型生成参数。当前常规入口未提供金额上限。

对正式结果可运行 `python -m _02_src._06_evaluation --model glm` 等命令离线生成各模型评价。所有参与模型均有预测后，用 `python -m _02_src._06_evaluation --common deepseek glm hunyuan qwen gpt` 在共同有效的房源上评价，并导出相同的房源清单。失败样本保持空白。
