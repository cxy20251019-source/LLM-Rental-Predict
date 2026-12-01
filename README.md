# LLM Rental Predict

三城房屋月租金预测：比较不同 LLM 在 zero-shot、random few-shot 和 similarity few-shot 条件下的表现。

## 项目约定

- 直接使用已划分的 Excel 数据，不进行清洗或重新划分；训练集仅用于参考样本选择，验证集用于参数确定，测试集用于最终评价。
- 每个城市、样本选择策略和 shot 数对应一个预测 Excel；0-shot 不区分选择策略。
- 每行对应同一个房源，列为样本 ID、真实租金及各模型预测租金（元/月）。不同模型使用相同的参考样本及顺序。
- 评价和绘图独立于 API 调用；失败记录单独保存，缺失预测不填 0。
- 不提交 API 密钥或未经授权的研究数据；本地将数据放入 `_01_data/`。

## 当前状态

已实现楼层规范、数据读取和正式 zero-shot 批量预测。

## 正式 zero-shot

用 `python _03_main.py zero-shot --models qwen hunyuan --city 北京` 运行选中的模型。模型简称为 `openai`、`glm`、`deepseek`、`qwen` 和 `hunyuan`。用 `--all-models` 显式全选。城市默认北京、上海和西安，可用 `--city 上海 西安` 多选。加上 `--dry-run` 可在本地预检本轮范围和提示词。

在 PyCharm 直接运行 `_03_experiments/_01_run_zero_shot.py`，无参数启动时会先显示说明，再在 Run 栏等待输入。看到 `运行参数 >` 后，可输入 `--models qwen --city 北京 --dry-run` 并按回车。直接按回车可退出。

入口固定读取所选城市的 `*_测试` 工作表。每条提示词只包含当前房源的特征，真实租金保留在结果表用于评价。结果分别保存在 `_04_results/predictions/<城市>/0_shot.xlsx`，续跑只补齐所选模型的空白预测。失败记录写入 `_04_results/logs/zero_shot_failures.jsonl`。

## 编号及运行顺序

- `_01_config.py` 管理实验配置，`_03_main.py` 提供数据准备与正式实验命令。
- `_01_data/`：原始及规范后的数据；`_02_src/`：按实验流程编号的核心模块；`_03_experiments/`：实验入口；`_04_results/`：输出；`_05_tests/`：测试；`_06_notebooks/`：探索。
- 运行 `python _03_main.py prepare-data` 生成楼层规范后的数据，读取函数为 `_02_src._01_data_loader.load_data`。
- 编号前的下划线用于保证 Python 模块名合法。原始 Excel 随仓库保留，生成的规范版数据默认忽略。
