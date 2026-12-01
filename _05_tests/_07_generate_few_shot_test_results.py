"""原有 50 条虚构房源的统一联调；Zero/Few-shot 使用同一固定测试集。"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from _01_config import FEATURE_COLUMNS, MAX_RETRIES, MODEL_ALIASES, MODELS, PROMPT_VERSION, RANDOM_SEED, ROOT, SHOTS
from _02_src._01_data_loader import ID_COLUMN
from _02_src._03_prompt_builder import build_prompt
from _02_src._05_result_writer import result_path
from _03_experiments._01_run_zero_shot import run_prepared_zero_shot
from _03_experiments._02_run_few_shot import run_few_shot
from _03_main import add_prediction_arguments, _parse_run_arguments

CSV_PATH = ROOT / "_01_data" / "test_data_50.csv"
TEST_RESULTS_DIR = Path(__file__).resolve().parent / "test_result" / "synthetic_split_30_20" / PROMPT_VERSION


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


async def generate_few_shot_test_results(
    *, shots=None, model_names=None, all_models=False, dry_run=False, concurrency=5,
    max_retries=MAX_RETRIES, pause_output_tokens=None, timeout_seconds=None,
    results_dir=TEST_RESULTS_DIR,
):
    """预测固定测试集全部 20 条；shots=0 也可用于对照联调。"""
    if shots is None:
        for k in SHOTS[1:]:
            if not await generate_few_shot_test_results(
                shots=k, model_names=model_names, all_models=all_models, dry_run=dry_run,
                concurrency=concurrency, max_retries=max_retries, pause_output_tokens=pause_output_tokens,
                timeout_seconds=timeout_seconds, results_dir=results_dir,
            ):
                print(f"{k}-shot 未完成，暂停后续联调。", flush=True)
                return False
        return True
    if isinstance(shots, bool) or shots not in SHOTS:
        raise ValueError(f"shots 必须为 {SHOTS}")
    train_df, test_df = load_synthetic_splits()
    if all_models and model_names is not None:
        raise ValueError("不能同时指定模型名称和全部模型")
    names = set(model_names) if model_names is not None else (
        {m["name"] for m in MODELS} if all_models else
        {MODEL_ALIASES["deepseek"]["name"]}
    )
    models = tuple(model for model in MODELS if model["name"] in names)
    if not models or len(models) != len(names):
        raise ValueError("请选择已配置的模型")

    options = dict(results_dir=results_dir, test_layout=True, concurrency=concurrency,
                   max_retries=max_retries, pause_output_tokens=pause_output_tokens,
                   timeout_seconds=timeout_seconds)
    if shots == 0:
        prompts = {row[ID_COLUMN]: build_prompt("北京", {k: row[k] for k in FEATURE_COLUMNS})
                   for row in test_df.to_dict("records")}
        if dry_run:
            print(f"北京 zero-shot：已生成 {len(prompts)} 条提示词，不调用 API")
            print(next(iter(prompts.values())))
            return True
        completed = await run_prepared_zero_shot({"北京": (test_df, prompts)}, models, **options)
    else:
        completed = await run_few_shot("北京", train_df, test_df, models, shots=shots,
                                       dry_run=dry_run, **options)
    if not dry_run:
        strategy = "random" if shots else None
        print(f"联调结果：{result_path('北京', shots=shots, strategy=strategy, results_dir=results_dir, test_layout=True)}")
    return completed


def main(argv=None, *, few_shot=True):
    """PyCharm 直接运行时显示帮助并等待输入；与正式实验使用同一解析器。"""
    parser = argparse.ArgumentParser(description=__doc__)
    add_prediction_arguments(parser, few_shot=few_shot, direct=True, synthetic=True)
    argv = sys.argv[1:] if argv is None else argv
    args = _parse_run_arguments(parser, parser, argv, interactive=argv == [])
    if args is None:
        return 0
    names = [MODEL_ALIASES[alias]["name"] for alias in args.models] if args.models else None
    if not args.dry_run:
        print("注意：以下联调预测全部 20 条虚构测试房源，调用真实 API 并可能产生费用。")
    try:
        complete = asyncio.run(generate_few_shot_test_results(
            shots=args.shots if few_shot else 0, model_names=names, all_models=args.all_models,
            dry_run=args.dry_run, concurrency=args.concurrency, max_retries=args.max_retries,
            pause_output_tokens=args.pause_output_tokens, timeout_seconds=args.timeout_seconds,
        ))
        return 0 if complete else 1
    except (KeyError, OSError, ValueError) as exc:
        print(f"联调停止：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
