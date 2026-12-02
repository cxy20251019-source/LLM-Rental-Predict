# LLM Rental Predict

北京、上海、西安房屋月租金预测，比较 zero-shot、random few-shot、similarity few-shot。当前已实现三城通用 Zero-shot、随机 Few-shot、联调和离线评价；相似度选择及绘图仍待实现。

## 实验规范

- 原始九张表已按每城 1200/400/400 划分；仅执行已有楼层规范化，不重新划分。Zero-shot 只预测测试集，训练和验证集只用于划分检查，不进入 Prompt。Few-shot 参考样本仅来自同城训练集；需要调参时使用验证集。
- 中文 Prompt、模型配置和全部数据来源保持一致，禁止将待预测房源真实租金、费用、ID 或链接作为模型输入。模型列表及请求参数统一由 `_01_config.py` 管理。
- 不重复实现核心模块；正式与虚构联调共用 `run_prepared_zero_shot`。虚构租金只是测试标签，不得用于正式评价。
- API 请求会产生费用。密钥只存本地 `.env` 或环境变量，不能提交 GitHub。

## 运行

先安装依赖，复制 `.env.example` 为本地 `.env` 并配置所需密钥。使用 Python 3.11+。

```bash
python -m pip install -r requirements.txt
python _03_main.py prepare-data
python _03_main.py zero-shot --all-models --dry-run
python -m unittest discover -s _05_tests -p "_*_test_*.py"
```

预检检查九表划分、跨集 ID 和测试 Prompt，不调用 API。离线单元测试也不调用真实 API。

正式预测示例（有费用）：

```bash
python _03_main.py zero-shot --models deepseek --city 上海 --limit 3 --concurrency 1
python _03_main.py zero-shot --models qwen hunyuan --city 北京 西安
python _03_main.py zero-shot --all-models
```

可选模型简称：`openai`、`glm`、`deepseek`、`qwen`、`hunyuan`。城市默认三城。`--limit 1-5` 限制每个城市、每个模型待预测条数，省略即处理全部空白。`--concurrency` 为每模型初始并发额度（默认 30，总预算 = 所选模型数 × 该值，仍为单 Python 进程）。模型完成、无待预测数据或因 API 错误暂停后，额度在剩余模型下一批请求时平均重分配。GPT-5.6-Sol、GLM-5.3-Flash 和 Hy4 的硬上限各为 30，其他模型的硬上限各为 80。可用额度分给尚未达到上限的模型。厂商限流仍可能发生，如遇限流可降低初始额度或单独运行模型。`--max-retries` 控制额外重试，`--timeout-seconds` 控制单次超时，`--pause-output-tokens` 在收到超阈值的响应后保存本批并暂停该模型，不是硬性预算或生成限制。

PyCharm 直接运行 `_03_experiments/_01_run_zero_shot.py` 会显示交互参数说明，例如输入 `--models qwen --city 北京 --dry-run`，回车执行；空行退出。

Few-shot 的 `--shots` 为可选参数，例如 `python _03_main.py few-shot --all-models` 依次运行 Random 1、5、10、20-shot；指定 `--shots 5` 则只运行 5-shot。各轮独立保存，续跑仅补空值。某轮未完成或触发暂停时，停止后续轮次以免重复发生 API 错误；解决问题后原命令续跑。Similarity 尚未实现，不包含在默认运行中。每条预测日志显示当前 Shot、城市及模型进度、当前轮累计成功数；默认四轮还显示所选城市和模型的总体成功进度（计入历史 Excel/SQLite 成功记录，失败不计入；`--limit` 不缩小完整实验的进度分母）。

## 输出及评价

`_04_results/predictions/<城市英文目录>/0_shot.xlsx`：主表保存房源 ID、真实租金、五模型预测及 Prompt；attempts 表记录最终响应文本、请求状态、返回模型 ID、配置指纹及 Token 用量。重试的中间失败不逐次计量，不能将日志中的 Token 费用当成账单。已完成的值不覆盖；旧表缺少日志时保留数值并标记未核验，不伪造历史记录。不同已记录配置禁止混用。失败留空并记录 JSONL，API 错误附带经过脱敏的服务端简要原因，可续跑；跨进程独占同一结果文件，运行时关闭 Excel/WPS。

```bash
python -m _02_src._06_evaluation --city 上海 --model deepseek
python -m _02_src._06_evaluation --city 北京 上海 西安 --common deepseek glm qwen hunyuan openai
```

评价离线运行，计算 RMSE、MAE、R²、成功率和共同有效样本指标，各城市独立输出到 `_04_results/metrics/<城市英文目录>/`。DeepSeek 费用仅是原有估算规则，须按实际账单核对；其他模型不估算费用。

## 目录

- `_01_config.py`：统一实验参数；`_03_main.py`：CLI 和数据准备入口。
- `_01_data/`：原始和本地规范数据；`_02_src/`：核心函数；`_03_experiments/`：正式执行器。
- `_04_results/`：正式输出；`_05_tests/`：离线测试和虚构数据联调；`_06_notebooks/`：探索。

### v2_geo 特征版本

正式及虚构联调统一使用19个字段，补入行政区、WGS84经纬度、燃气、看房、租期和入住；车位、维护时间、付款方式（含押一付一标签）不进入 Prompt。明确有/无按记录保留，未列设施或标签为未知，燃气与配套标注冲突时同时保留并提示。旧版不含经纬度的预测已清除；当前 v2_geo 正式结果统一位于原 `_04_results/` 目录，不再增加版本子目录。

### 非联网实验（固定配置）

Zero-shot 与 Few-shot 均不声明工具。OpenAI 不传 `tools` 或 `tool_choice`（无工具时默认不调用工具，以兼容实际接口）；DeepSeek 传入 `tool_choice="none"`；千问通过 SDK `extra_body={"enable_search": False}` 显式关闭内置搜索；GLM 与腾讯 TokenHub 不传搜索工具/搜索选项（TokenHub 文档的 enable 字段固定为 true，仅用于开启搜索）。客户端拒绝开启工具或搜索的请求参数，并拒绝返回明确工具调用、网页引用或搜索用量证据的响应。不自动移除关闭参数后重试。模型配置指纹包含请求选项；如旧预测配置不一致，应使用独立结果或清理旧结果后重新运行。第三方 Base URL 可能改写参数或隐藏服务端检索，需实际接口联调核实，缺少搜索证据不等于绝对证明没有搜索。正式实验仍需连接模型 API，并非切断客户端网络。
