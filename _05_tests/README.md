# 测试

运行离线单元测试：`python -m unittest discover -s _05_tests -p "_*_test_*.py"`。

## 虚构数据 API 联调（真实请求可能产生费用）

`_01_data/test_data_50.csv` 的 50 条房源全部为人工构造，固定随机种子 42 划分为 30 条训练样本与 20 条测试样本。Zero-shot 和 random Few-shot 预测完全相同的 20 条测试房源，不设预测条数限制。租金仅为虚构标签，不用于正式准确性评价。

在 PyCharm 直接运行下列任一脚本，会先展示参数帮助并等待控制台输入；空行退出。正式请求必须明确选择模型。

- Zero-shot：`_05_tests/_04_generate_test_results.py`，输入 `--models deepseek`。
- Few-shot：`_05_tests/_07_generate_few_shot_test_results.py`，输入 `--models deepseek --shots 5`。
- 五模型：Few-shot 输入 `--all-models --shots 20`。
- 免费预检：Few-shot 输入 `--shots 5 --dry-run`；Zero-shot 输入 `--dry-run`。

两者共享模型选择、并发、重试、超时、暂停阈值参数。Few-shot 唯一额外参数为可选 `--shots`（1、5、10、20）；省略时依次运行全部四轮。GLM 并发硬上限 30，其余模型 80。也可在终端通过相同命令行参数运行。联调固定北京标签，不使用真实三城 Excel。

## 联调结果

统一写入 `_05_tests/test_result/synthetic_split_30_20/v2_geo/Beijing/`。Zero-shot 为 `0_shot.xlsx`，Few-shot 为 `random_5_shot.xlsx` 等，各有独立 SQLite 日志。旧联调结果保留在旧目录，不混用。Excel 保留虚构租金、预测值、完整提示词与 attempts 记录。相同配置续跑仅处理所选模型的空白预测，提示词或数据不一致时停止。联调结果不得纳入正式实验。

API 临时错误按既有重试机制退避，保存失败时按既有机制重试，不重新请求模型；实际 API 重试可能产生额外费用。

新版虚构 CSV 增加7个字段（含人工生成坐标），全部仍为虚构测试属性。原始测试划分不变，v2_geo 独立保存结果；不复用旧版预测。
