"""使用原有 50 条虚构房源联调 random few-shot；正式请求会产生 API 费用。"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from _01_config import MAX_RETRIES, MODELS, RANDOM_SEED, ROOT, SHOTS
from _02_src._01_data_loader import ID_COLUMN
from _02_src._05_result_writer import result_path
from _03_experiments._02_run_few_shot import run_few_shot

CSV_PATH = ROOT / "_01_data" / "test_data_50.csv"
TEST_RESULTS_DIR = Path(__file__).resolve().parent / "test_result"


def load_synthetic_splits():
    """固定随机划分为 30 条训练样本和 20 条测试样本；原 CSV 不变。"""
    data = pd.read_csv(CSV_PATH, encoding="utf-8-sig",
                       dtype={ID_COLUMN: str}, keep_default_na=False)
    if (len(data) != 50 or not data[ID_COLUMN].str.fullmatch(r"SYNTHETIC-\d{3}").all()
            or not data[ID_COLUMN].is_unique
            or not data["标题"].str.contains("虚构测试小区", regex=False).all()):
        raise ValueError("联调只允许使用原有 50 条互不重复的虚构房源")
    shuffled = data.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return shuffled.iloc[:30].copy(), shuffled.iloc[30:].copy()


async def generate_few_shot_test_results(*, shots=5, all_models=False,
                                         limit=10, dry_run=False):
    """可直接调用的联调函数；默认 DeepSeek、5-shot、10 条虚构测试房源。"""
    train_df, test_df = load_synthetic_splits()
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= len(test_df):
        raise ValueError("联调测试条数必须在 1 到 20 之间")
    test_df = test_df.head(limit).copy()
    models = MODELS if all_models else tuple(
        model for model in MODELS if model["api_key_env"] == "DEEPSEEK_API_KEY"
    )
    group = f"five_models_{limit}" if all_models else f"deepseek_{limit}"
    results_dir = TEST_RESULTS_DIR / "few_shot" / group
    completed = await run_few_shot(
        "北京", train_df, test_df, models, shots=shots,
        results_dir=results_dir, test_layout=True, dry_run=dry_run,
        concurrency=5 if all_models else 1,
        max_retries=1 if all_models else MAX_RETRIES,
    )
    if not dry_run:
        print(f"联调结果：{result_path('北京', shots=shots, strategy='random', results_dir=results_dir, test_layout=True)}")
    return completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, choices=SHOTS[1:], default=5,
                        help="每条待预测房源的参考示例数量（默认 5）")
    parser.add_argument("--all-models", action="store_true", help="同时联调所有配置模型")
    parser.add_argument("--limit", type=int, default=10, help="测试房源数量（1–20，默认 10）")
    parser.add_argument("--dry-run", action="store_true", help="仅生成提示词，不调用 API")
    args = parser.parse_args()
    if not args.dry_run:
        print("注意：以下联调会调用真实 API 并可能产生费用；数据全部为虚构。")
    raise SystemExit(0 if asyncio.run(generate_few_shot_test_results(
        shots=args.shots, all_models=args.all_models,
        limit=args.limit, dry_run=args.dry_run,
    )) else 1)
