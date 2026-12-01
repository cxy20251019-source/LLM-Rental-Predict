# 测试

默认离线测试使用模拟 API，不产生费用。

运行全部离线单元测试：`python -m unittest discover -s _05_tests -p "_*_test_*.py"`。虚构数据联调与正式实验均调用 `run_prepared_zero_shot`，区别只在数据来源、输出路径及联调参数。

## DeepSeek 真实 API 联调（会产生费用）

`_01_data/test_data_50.csv` 包含 50 条独立生成的虚构房源，所有小区、编号、房源属性及租金均为人工构造的测试值，未使用原始 Excel 或真实房源。租金列仅为测试结果表占位标签，不能用作真实预测准确性评价。

运行 `python _05_tests/_04_generate_test_results.py`，使用本地 `.env` 的 DeepSeek 配置，每条独立 Zero-shot 请求，首次最多 50 条房源，每条临时网络/API异常最多额外重试 3 次。成功结果写入 `_05_tests/test_result/Beijing/0_shot.xlsx`，其他模型列空白。重复运行仅处理尚未成功的房源。虚构租金仅用于结果表，不发送给模型。联调结果不得纳入正式实验。

联调结果表额外保存完整 `提示词` 列，用于人工核查；正式实验也保存提示词与 attempts 调用记录。

## 五模型真实 API 联调（会产生费用）

运行 `python _05_tests/_04_generate_test_results.py --all-models --limit 10`，让五个模型并发预测同一批虚构房源的前 10 条。每个模型独立最多同时请求 5 条房源（五模型总计最多 25 条），临时错误最多额外重试一次。文件保存到 `_05_tests/test_result/five_models_10/Beijing/0_shot.xlsx`，重复运行时继续处理空白预测。

## DeepSeek 结果目录说明

运行 `_05_tests/_04_generate_test_results.py` 后，结果保存至 `Beijing/0_shot.xlsx`。仅用于联调，不纳入正式实验或准确性评价。Excel 中的真实租金列实际为虚构测试标签，以保留正式输出结构。各城市目录下直接保存各 shot 的 Excel；few-shot 使用 `random_5_shot.xlsx`、`similarity_5_shot.xlsx` 等文件名区分策略。旧目录不再使用；生成的 Excel 默认不提交 GitHub。

测试表最后一列为 `提示词`，保存每条房源发送给模型的完整文本。已有无提示词列的表自动补列并保留预测；对于已有预测，补入的文本为当前模板重建，单元格批注注明未核验是否与原请求完全一致。已有提示词与当前模板不一致时停止，避免混合实验。

`test_result/` 只保存运行生成的结果表和进程锁文件，不存放测试代码或说明文件；首次运行时自动创建。

API 临时错误（连接失败、超时、408、429、5xx）采用 2/4/8 秒退避（尊重更长的 Retry-After）。连接、限流或其他 API 错误重试耗尽后暂停该模型，其他模型继续；无效输出留空后继续。保存遇文件占用时每隔 5 秒额外重试 3 次，只重试保存，不请求模型。全部保存重试失败则保留完整临时 Excel 并停止，关闭文件后可核对并用它替换原表，再续跑。重试 API 可能产生额外费用。
