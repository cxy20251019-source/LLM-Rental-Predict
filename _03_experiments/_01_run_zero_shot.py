"""对所选城市的测试集运行正式 zero-shot 预测。"""

import asyncio
import json
import sys
from collections.abc import Collection
from datetime import datetime, timezone
from pathlib import Path

if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _03_main import main

    raise SystemExit(main(sys.argv[1:], zero_shot_only=True))

from openai import APIError

from _01_config import CITIES, CONCURRENCY, DATA_PATH, FEATURE_COLUMNS, MODELS, RESULTS_DIR
from _02_src._01_data_loader import load_data, split_data
from _02_src._03_prompt_builder import build_prompt
from _02_src._04_llm_client import create_client, predict_rent_with_retry
from _02_src._05_result_writer import ResultWriter


def _prepare_city(city, data_path):
    data = load_data(city, "test", path=data_path)
    features, _, house_ids = split_data(data, list(FEATURE_COLUMNS))
    if data.empty or house_ids.isna().any() or house_ids.str.strip().eq("").any() or house_ids.duplicated().any():
        raise ValueError(f"{city}_测试必须包含房源，且房源编号非空、唯一")

    prompts = {
        house_id: build_prompt(city, row, examples=None)
        for house_id, row in zip(house_ids, features.to_dict(orient="records"), strict=True)
    }
    return data, prompts


def _record_failure(log_path, model_name, stage, error, *, city=None, house_id=None):
    status = getattr(error, "status_code", None)
    entry = {
        "time": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "city": city,
        "house_id": house_id,
        "stage": stage,
        "error": type(error).__name__,
        "http_status": status,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")
    reason = f"HTTP {status}" if status is not None else entry["error"]
    print(f"{model_name} {city or ''} {house_id or ''} {stage}失败（{reason}）", flush=True)


async def _run_model(model, city_runs, slots, log_path):
    name = model["name"]
    pending = [
        (city, writer, prompts, writer.pending_ids(name))
        for city, (writer, prompts) in city_runs.items()
    ]
    total_pending = sum(len(house_ids) for _, _, _, house_ids in pending)
    if total_pending == 0:
        return
    print(f"{name} 待预测 {total_pending} 条", flush=True)

    try:
        client = create_client(model)
    except ValueError as error:
        _record_failure(log_path, name, "API 配置", error)
        return

    async with client:
        for city, writer, prompts, house_ids in pending:
            if not house_ids:
                continue
            label = f"{city} / {name}"
            total = len(prompts)
            saved = total - len(house_ids)
            print(f"{label} 开始预测，已保存 {saved}/{total} 条", flush=True)
            for house_id in house_ids:
                try:
                    async with slots:
                        rent = await predict_rent_with_retry(client, model, prompts[house_id])
                except APIError as error:
                    _record_failure(log_path, name, "API 请求", error, city=city, house_id=house_id)
                    # 统一重试结束后暂停该模型，其余模型继续写入结果。
                    return
                except ValueError as error:
                    _record_failure(log_path, name, "解析预测", error, city=city, house_id=house_id)
                    continue
                writer.write_prediction(house_id, name, rent)
                saved += 1
                print(f"{label} 已保存 {saved}/{total} 条", flush=True)


async def run_zero_shot(
    *,
    data_path=DATA_PATH,
    results_dir=RESULTS_DIR,
    dry_run=False,
    model_names: Collection[str] | None = None,
    cities: Collection[str] | None = None,
) -> bool:
    """构造测试集提示词，可预检数据或保存可续跑的预测。"""
    models = MODELS
    if model_names is not None:
        names = set(model_names)
        models = tuple(model for model in MODELS if model["name"] in names)
        if not models or len(models) != len(names):
            raise ValueError("请选择至少一个已配置的模型")

    selected_cities = CITIES
    if cities is not None:
        requested_cities = set(cities)
        selected_cities = tuple(city for city in CITIES if city in requested_cities)
        if not selected_cities or len(selected_cities) != len(requested_cities):
            raise ValueError("请选择至少一个已配置的城市")

    mode = "本地预检" if dry_run else "正式预测"
    print(f"Zero-shot {mode}，输入文件 {data_path}", flush=True)
    print(f"Zero-shot 本轮模型 {'、'.join(model['name'] for model in models)}", flush=True)
    print(f"Zero-shot 本轮城市 {'、'.join(selected_cities)}", flush=True)
    prepared = {city: _prepare_city(city, data_path) for city in selected_cities}
    for city, (_, prompts) in prepared.items():
        print(f"{city}_测试 {len(prompts)} 条房源", flush=True)
    if dry_run:
        count = sum(len(prompts) for _, prompts in prepared.values())
        print(f"预检通过，共 {count} 条测试房源，覆盖 {len(models)} 个模型", flush=True)
        return True

    if CONCURRENCY < 1:
        raise ValueError("CONCURRENCY 必须为正数")
    slots = asyncio.Semaphore(CONCURRENCY)
    log_path = Path(results_dir) / "logs" / "zero_shot_failures.jsonl"
    city_runs = {}
    tasks = []
    try:
        for city, (data, prompts) in prepared.items():
            writer = ResultWriter(city, data, shots=0, split="test", results_dir=results_dir)
            city_runs[city] = (writer, prompts)
            print(f"{city} 结果表 {writer.path}", flush=True)

        tasks = [asyncio.create_task(_run_model(model, city_runs, slots, log_path)) for model in models]
        await asyncio.gather(*tasks)
        remaining = 0
        for city, (writer, prompts) in city_runs.items():
            total = len(prompts) * len(models)
            missing = sum(len(writer.pending_ids(model["name"])) for model in models)
            print(f"{city} 已保存 {total - missing}/{total} 条预测", flush=True)
            remaining += missing
        if remaining:
            print(f"Zero-shot 本轮结束，待补 {remaining} 条预测。失败记录 {log_path}", flush=True)
        else:
            print("Zero-shot 所选模型的预测已全部保存", flush=True)
        return remaining == 0
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for writer, _ in city_runs.values():
            writer.workbook.close()
