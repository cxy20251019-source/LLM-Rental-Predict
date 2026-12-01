"""随机 few-shot 实验：复用现有的批量推理、重试和结果保存流程。"""
import hashlib
import json
import math
import sqlite3
from contextlib import closing
import re
import sys
from pathlib import Path

if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _03_main import main
    raise SystemExit(main(sys.argv[1:], few_shot_only=True))

from _01_config import (
    CITIES, CONCURRENCY, DATA_PATH, FEATURE_COLUMNS, MAX_RETRIES, MODELS, PROMPT_LANGUAGE,
    RANDOM_SEED, RESULTS_DIR, SHOTS,
)
from _02_src._01_data_loader import ID_COLUMN, TARGET_COLUMN, load_city_data
from _02_src._02_selection import select_random_examples
from _02_src._03_prompt_builder import build_prompt, format_property
from _03_experiments._01_run_zero_shot import PredictionProgress, run_prepared_zero_shot
from _02_src._05_result_writer import result_path
from openpyxl import load_workbook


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


def _existing_successes(path, model_names):
    """只读统计 Excel 与 SQLite 成功值的并集；重复事件不重复计数。"""
    keys = set()
    def add(house_id, model, rent):
        if house_id is not None and model in model_names and isinstance(rent, (int, float)) and not isinstance(rent, bool) and math.isfinite(rent) and rent > 0:
            keys.add((str(house_id), model))
    if path.exists():
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            rows = book["predictions"].iter_rows(values_only=True)
            headers = next(rows)
            if headers[0] != ID_COLUMN:
                raise ValueError(f"结果表 ID 列不正确：{path}")
            for row in rows:
                for model in model_names:
                    if model in headers:
                        add(row[0], model, row[headers.index(model)])
        finally:
            book.close()
    journal = path.with_suffix(".sqlite3")
    if journal.exists():
        with closing(sqlite3.connect(journal.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for (payload,) in db.execute("SELECT payload FROM events"):
                house_id, model, _, _, rent = json.loads(payload)["values"][:5]
                add(house_id, model, rent)
    return len(keys)


def _batch_progress(results_dir, model_names, cities, expected_sizes):
    names = set(model_names) if model_names is not None else {m["name"] for m in MODELS}
    selected = tuple(cities) if cities is not None else CITIES
    totals = dict.fromkeys(SHOTS[1:], expected_sizes[2] * len(names) * len(selected))
    saved = {}
    for shots in SHOTS[1:]:
        saved[shots] = 0
        for city in selected:
            path = result_path(city, shots=shots, strategy="random", results_dir=results_dir)
            try:
                saved[shots] += _existing_successes(path, names)
            except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
                # 进度预览不替代本轮 ResultWriter 的正式校验。
                print(f"进度快照读取失败：{city} {shots}-shot（{type(exc).__name__}），进入该轮后重新统计。", flush=True)
    return PredictionProgress(totals, saved)


async def run_few_shot_experiment(
    *, shots=None, data_path=DATA_PATH, results_dir=RESULTS_DIR, dry_run=False,
    model_names=None, cities=None, limit=None, concurrency=CONCURRENCY,
    max_retries=MAX_RETRIES, pause_output_tokens=None, timeout_seconds=None,
    expected_sizes=(1200, 400, 400), progress=None,
):
    """正式实验：默认依次运行全部非零 shot，单轮完成后再开始下一轮。"""
    if shots is None:
        progress = None if dry_run else _batch_progress(results_dir, model_names, cities, expected_sizes)
        for index, k in enumerate(SHOTS[1:], 1):
            print(f"[{k}-shot] 第 {index}/{len(SHOTS)-1} 轮", flush=True)
            if not await run_few_shot_experiment(
                shots=k, data_path=data_path, results_dir=results_dir, dry_run=dry_run,
                model_names=model_names, cities=cities, limit=limit, concurrency=concurrency,
                max_retries=max_retries, pause_output_tokens=pause_output_tokens,
                timeout_seconds=timeout_seconds, expected_sizes=expected_sizes, progress=progress,
            ):
                print(f"{k}-shot 未完成，暂停后续 shot；以原参数续跑即可。", flush=True)
                return False
        return True
    names = set(model_names) if model_names is not None else {m["name"] for m in MODELS}
    models = tuple(m for m in MODELS if m["name"] in names)
    requested = set(cities) if cities is not None else set(CITIES)
    selected = tuple(city for city in CITIES if city in requested)
    if not models or len(models) != len(names) or not selected or len(selected) != len(requested):
        raise ValueError("请选择已配置的城市及模型")

    prepared = {}
    for city in selected:
        frames = load_city_data(city, data_path)
        all_ids = set()
        for name, frame, expected in zip(("训练", "验证", "测试"), frames, expected_sizes, strict=True):
            ids = frame[ID_COLUMN]
            normalized = ids.astype(str).str.strip()
            group = set(normalized)
            if (len(ids) != expected or ids.isna().any() or normalized.eq("").any()
                    or len(group) != expected or all_ids & group):
                raise ValueError(f"{city}_{name} 的样本数量或跨集房源编号不正确")
            all_ids.update(group)
        train, _, test = frames
        prepared[city] = prepare_few_shot(city, train, test, shots=shots)

    print(f"Random {shots}-shot {'本地预检' if dry_run else '正式预测'}："
          f"{'、'.join(selected)} / {'、'.join(m['name'] for m in models)}", flush=True)
    for city, (_, prompts) in prepared.items():
        print(f"{city}_测试 {len(prompts)} 条房源", flush=True)
        if dry_run:
            print(next(iter(prompts.values())))
    if dry_run:
        return True
    return await run_prepared_zero_shot(
        prepared, models, results_dir=results_dir, shots=shots, strategy="random",
        limit=limit, concurrency=concurrency, max_retries=max_retries,
        pause_output_tokens=pause_output_tokens, timeout_seconds=timeout_seconds, progress=progress,
    )
