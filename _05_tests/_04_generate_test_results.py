"""使用完全虚构的房源进行 Zero-shot API 联调（会产生 API 费用）。"""
import argparse
import asyncio
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from openai import APIConnectionError, APIError, APIStatusError

from _01_config import ROOT, MODELS, FEATURE_COLUMNS, MAX_RETRIES
from _02_src._03_prompt_builder import build_prompt
from _02_src._04_llm_client import create_client, predict_rent_with_retry
from _02_src._05_result_writer import ResultWriter

CSV_PATH = ROOT / "_01_data" / "test_data_50.csv"
TEST_RESULTS_DIR = Path(__file__).resolve().parent / "test_result"


async def _run_model(model, writer, prompts, *, stop_on_connection_error):
    name = model["name"]
    pending = writer.pending_ids(name)
    total = len(prompts)
    print(f"{name} 已保存 {total - len(pending)}/{total}，待预测 {len(pending)} 条", flush=True)
    if not pending:
        return

    try:
        client = create_client(model)
    except ValueError:
        print(f"{name} 的 API 配置无效，请检查 .env", flush=True)
        return

    retries = 1 if stop_on_connection_error else MAX_RETRIES
    async with client:
        for index, house_id in enumerate(pending, 1):
            label = f"{name} [{index}/{len(pending)}] {house_id}"
            try:
                rent = await predict_rent_with_retry(client, model, prompts[house_id], max_retries=retries)
            except APIStatusError as exc:
                code = str(exc.code or "")
                suffix = f"（{code}）" if re.fullmatch(r"[A-Za-z0-9_]{1,40}", code) else ""
                print(f"{label} 请求失败，HTTP {exc.status_code}{suffix}", flush=True)
                if exc.status_code in (400, 401, 402, 403, 404, 429):
                    break
            except APIConnectionError as exc:
                cause = type(exc.__cause__).__name__ if exc.__cause__ else type(exc).__name__
                print(f"{label} 连接重试耗尽（{cause}）", flush=True)
                if stop_on_connection_error:
                    break
            except APIError as exc:
                print(f"{label} 请求失败（{type(exc).__name__}）", flush=True)
                break
            except ValueError as exc:
                print(f"{label} 输出无效，{exc}", flush=True)
            else:
                writer.write_prediction(house_id, name, rent)
                print(f"{label} 预测租金 {rent:g} 元/月", flush=True)


async def generate_test_results(*, all_models=False, limit=None):
    """按模型并发联调，成功的预测直接保存，重复运行时补齐空白结果。"""
    data = pd.read_csv(CSV_PATH, encoding="utf-8-sig", dtype={"房源编号": str}, keep_default_na=False)
    if len(data) != 50 or not data["房源编号"].str.fullmatch(r"SYNTHETIC-\d{3}").all():
        raise ValueError("联调仅允许 50 条虚构房源（SYNTHETIC 编号）")
    if not data["标题"].str.contains("虚构测试小区", regex=False).all():
        raise ValueError("联调 CSV 必须使用虚构小区")

    if limit is None:
        limit = 10 if all_models else len(data)
    if not 1 <= limit <= len(data):
        raise ValueError(f"联调条数必须在 1 到 {len(data)} 之间")

    models = MODELS if all_models else (next(m for m in MODELS if m["api_key_env"] == "DEEPSEEK_API_KEY"),)
    results_dir = TEST_RESULTS_DIR
    if all_models:
        results_dir /= f"five_models_{limit}"
    elif limit < len(data):
        results_dir /= f"deepseek_{limit}"
    data = data.head(limit)

    # 提前构建所有提示词，确保格式正确再发送付费请求。
    prompts = {
        row["房源编号"]: build_prompt("北京", row.loc[list(FEATURE_COLUMNS)], language="zh")
        for _, row in data.iterrows()
    }
    writer = ResultWriter("北京", data, shots=0, results_dir=results_dir, test_layout=True, prompts=prompts)
    print(f"结果文件 {writer.path}", flush=True)

    tasks = [
        asyncio.create_task(_run_model(model, writer, prompts, stop_on_connection_error=all_models))
        for model in models
    ]
    try:
        await asyncio.gather(*tasks)
        for model in models:
            name = model["name"]
            print(f"{name} 已保存 {limit - len(writer.pending_ids(name))}/{limit} 条", flush=True)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.workbook.close()

    return writer.path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用虚构房源测试租金预测 API")
    parser.add_argument("--all-models", action="store_true", help="并发调用全部模型，默认使用前 10 条")
    parser.add_argument("--limit", type=int, help="使用虚构测试集的前 N 条房源")
    args = parser.parse_args()
    asyncio.run(generate_test_results(all_models=args.all_models, limit=args.limit))
