"""随机 few-shot 实验：复用现有的批量推理、重试和结果保存流程。"""
import hashlib
import re

import pandas as pd

from _01_config import (
    CONCURRENCY, FEATURE_COLUMNS, MAX_RETRIES, PROMPT_LANGUAGE,
    RANDOM_SEED, RESULTS_DIR, SHOTS,
)
from _02_src._01_data_loader import ID_COLUMN, TARGET_COLUMN
from _02_src._02_selection import select_random_examples
from _02_src._03_prompt_builder import build_prompt, format_property
from _03_experiments._01_run_zero_shot import run_prepared_zero_shot


def prepare_few_shot(city, train_df, test_df, *, shots,
                     seed=RANDOM_SEED, language=PROMPT_LANGUAGE):
    """由同城训练集和测试集生成随机 few-shot 提示词，不调用 API。"""
    if isinstance(shots, bool) or shots not in SHOTS or shots == 0:
        raise ValueError(f"Few-shot 的 shots 必须为 {SHOTS[1:]}")
    if shots > len(train_df) or test_df.empty:
        raise ValueError("训练样本不足或测试集为空")
    all_ids = set()
    for name, frame in (("训练集", train_df), ("测试集", test_df)):
        missing = set((*FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN)) - set(frame.columns)
        if missing:
            raise ValueError(f"{name}缺少字段：{sorted(missing)}")
        ids = frame[ID_COLUMN]
        normalized = ids.astype(str).str.strip()
        if ids.isna().any() or normalized.eq("").any() or normalized.duplicated().any():
            raise ValueError(f"{name}存在无效或重复房源编号")
        group = set(normalized)
        if all_ids & group:
            raise ValueError("训练集与测试集存在重叠房源编号")
        all_ids.update(group)

    prompts = {}
    for row in test_df.to_dict("records"):
        house_id = str(row[ID_COLUMN])
        # 每个目标单独随机抽样；相同房源与种子可复现，所有模型共享该提示词。
        key = f"{seed}:{city}:{house_id}".encode("utf-8")
        row_seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
        examples = select_random_examples(train_df, shots, seed=row_seed)
        target = {column: row[column] for column in FEATURE_COLUMNS}
        description = format_property(target, language)
        if house_id in description or re.search(
            r"https?://|[¥￥]\s*[\d０-９]|[\d０-９][\d０-９,.，]*\s*(?:千|万)?\s*(?:元|块)|"
            r"(?:租金|月租|押金|服务费|中介费)\s*[:：=]?\s*[\d０-９]",
            description, re.IGNORECASE,
        ):
            raise ValueError(f"{city} 房源 {house_id} 的描述疑似包含编号、链接或价格")
        prompts[house_id] = build_prompt(city, target, examples=examples, language=language)
    return test_df, prompts


async def run_few_shot(
    city, train_df, test_df, models, *, shots, seed=RANDOM_SEED,
    language=PROMPT_LANGUAGE, results_dir=RESULTS_DIR, test_layout=False,
    concurrency=CONCURRENCY, max_retries=MAX_RETRIES,
    pause_output_tokens=None, timeout_seconds=None, dry_run=False,
):
    """运行指定 shot 的随机 few-shot 预测；训练集只用于提供带标签的示例。"""
    data, prompts = prepare_few_shot(
        city, train_df, test_df, shots=shots, seed=seed, language=language,
    )
    if dry_run:
        print(f"{city} random {shots}-shot：已生成 {len(prompts)} 条提示词，不调用 API")
        print(next(iter(prompts.values())))
        return True

    return await run_prepared_zero_shot(
        {city: (data, prompts)}, models, results_dir=results_dir,
        test_layout=test_layout, shots=shots, strategy="random",
        concurrency=concurrency, max_retries=max_retries,
        pause_output_tokens=pause_output_tokens, timeout_seconds=timeout_seconds,
    )
