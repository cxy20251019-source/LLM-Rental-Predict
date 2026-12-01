"""50 条完全虚构房源 API 联调；复用正式 Zero-shot 执行器（会产生费用）。"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from _01_config import ROOT, MODELS, FEATURE_COLUMNS, MAX_RETRIES
from _02_src._03_prompt_builder import build_prompt
from _02_src._05_result_writer import result_path
from _03_experiments._01_run_zero_shot import run_prepared_zero_shot

CSV_PATH = ROOT / "_01_data" / "test_data_50.csv"
TEST_RESULTS_DIR = Path(__file__).resolve().parent / "test_result"


async def generate_test_results(*, all_models=False, limit=None):
    data = pd.read_csv(CSV_PATH, encoding="utf-8-sig", dtype={"房源编号": str}, keep_default_na=False)
    if len(data) != 50 or not data["房源编号"].str.fullmatch(r"SYNTHETIC-\d{3}").all():
        raise ValueError("联调仅允许 50 条虚构房源")
    if not data["标题"].str.contains("虚构测试小区", regex=False).all():
        raise ValueError("联调 CSV 必须使用虚构小区")
    limit = (10 if all_models else len(data)) if limit is None else limit
    if not 1 <= limit <= len(data):
        raise ValueError("联调条数必须在 1 到 50 之间")
    models = MODELS if all_models else (next(m for m in MODELS if m["api_key_env"] == "DEEPSEEK_API_KEY"),)
    results_dir = TEST_RESULTS_DIR
    if all_models:
        results_dir /= f"five_models_{limit}"
    elif limit < len(data):
        results_dir /= f"deepseek_{limit}"
    data = data.head(limit)
    prompts = {row["房源编号"]: build_prompt("北京", row.loc[list(FEATURE_COLUMNS)], language="zh")
               for _, row in data.iterrows()}
    completed = await run_prepared_zero_shot(
        {"北京": (data, prompts)}, models, results_dir=results_dir, test_layout=True,
        concurrency=5 if all_models else 1, max_retries=1 if all_models else MAX_RETRIES,
    )
    print(f"联调结果：{result_path('北京', results_dir=results_dir, test_layout=True)}")
    return completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-models", action="store_true", help="同时联调五个模型，默认前10条")
    parser.add_argument("--limit", type=int, help="使用虚构测试集的前 N 条")
    args = parser.parse_args()
    raise SystemExit(0 if asyncio.run(generate_test_results(all_models=args.all_models, limit=args.limit)) else 1)
