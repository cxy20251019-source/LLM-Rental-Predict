"""在既有上海测试集上运行中文 Zero-shot 实验。"""
import asyncio
import hashlib
import json
import os
import re
from contextlib import contextmanager

from openai import APIConnectionError, APIError, APIStatusError

from _01_config import CONCURRENCY, DATA_PATH, FEATURE_COLUMNS, MAX_RETRIES, RESULTS_DIR, SHANGHAI_MODELS
from _02_src._01_data_loader import ID_COLUMN, load_city_data, split_data
from _02_src._03_prompt_builder import build_prompt
from _02_src._04_llm_client import create_client, parse_completion, predict_rent_with_retry
from _02_src._05_result_writer import ResultWriter, result_path


def prepare_shanghai(path=DATA_PATH):
    """检查既有划分，只用测试集的白名单字段构建提示词。"""
    if not path.is_file():
        raise ValueError("找不到楼层规范后的工作簿，请先运行 python _02_fix_data.py")
    train, validation, test = load_city_data("上海", path)
    all_ids = set()
    for name, frame, expected in (
        ("训练", train, 1200), ("验证", validation, 400), ("测试", test, 400),
    ):
        ids = frame[ID_COLUMN]
        if len(ids) != expected or ids.isna().any() or ids.str.strip().eq("").any():
            raise ValueError(f"上海{name}集应有 {expected} 条带房源编号的记录")
        group = set(ids)
        if len(group) != expected or all_ids.intersection(group):
            raise ValueError(f"上海{name}集存在重复或跨集重叠的房源编号")
        all_ids.update(group)

    features, _, ids = split_data(test, list(FEATURE_COLUMNS))
    prompts = {}
    for house_id, (_, feature_row) in zip(ids, features.iterrows()):
        try:
            prompt = build_prompt("上海", feature_row, language="zh")
        except (KeyError, ValueError) as exc:
            raise ValueError(f"上海测试集房源 {house_id} 无法构建现有提示词：{exc}") from exc
        property_text = prompt.split("\n\n", 1)[-1]
        if house_id in property_text or re.search(
            r"https?://|[¥￥]\s*[\d０-９]|[\d０-９][\d０-９,.，]*\s*(?:千|万)?\s*(?:元|块)|"
            r"(?:租金|月租|押金|服务费|中介费)\s*[:：=]?\s*[\d０-９]",
            property_text, re.IGNORECASE,
        ):
            raise ValueError(f"上海测试集房源 {house_id} 的提示词疑似包含编号、链接或价格")
        prompts[house_id] = prompt
    return test, prompts


@contextmanager
def result_lock(path):
    """锁随进程关闭释放，避免两个模型同时覆盖同一个 Excel。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock.log").open("a+b") as lock:
        try:
            lock.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("上海结果表正在被另一个实验写入，请串行运行五个模型") from exc
        yield


async def run_shanghai(model_key, data, prompts, *, limit=None, results_dir=RESULTS_DIR,
                       pause_output_tokens=None, timeout_seconds=None, concurrency=1,
                       max_retries=MAX_RETRIES):
    if not 1 <= concurrency <= CONCURRENCY:
        raise ValueError(f"并发数必须在 1 到 {CONCURRENCY} 之间")
    model = SHANGHAI_MODELS[model_key]
    name = model["name"]
    path = result_path("上海", results_dir=results_dir)
    client = create_client(model) if timeout_seconds is None else create_client(model, timeout_seconds=timeout_seconds)

    async def request(house_id):
        response = None
        rent = None
        stop = False
        try:
            response = await predict_rent_with_retry(
                client, model, prompts[house_id], return_completion=True, max_retries=max_retries,
            )
            rent = parse_completion(response)
            status = "成功"
        except APIStatusError as exc:
            status = f"HTTP {exc.status_code}"
            stop = exc.status_code != 408 and exc.status_code < 500
        except APIConnectionError:
            status = "连接或超时重试耗尽"
        except APIError as exc:
            status = type(exc).__name__
            stop = True
        except ValueError as exc:
            stop = response is None
            status = "请求无效" if stop else f"输出无效：{exc}"
        return house_id, response, rent, status, stop

    async with client:
        settings = (model["model"], str(client.base_url).rstrip("/"), model["request_options"])
        config_id = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        with result_lock(path):
            writer = ResultWriter(
                "上海", data, results_dir=results_dir, prompts=prompts,
                model_names=(item["name"] for item in SHANGHAI_MODELS.values()),
            )
            try:
                writer.check_run_config(name, config_id)
                pending = writer.pending_ids(name)
                batch = pending[:limit]
                print(f"{name}：已保存 {len(data) - len(pending)}/{len(data)}；本次处理 {len(batch)} 条")
                failures = 0
                paused = False
                for offset in range(0, len(batch), concurrency):
                    started = [request(house_id) for house_id in batch[offset:offset + concurrency]]
                    for finished in asyncio.as_completed(started):
                        house_id, response, rent, status, stop = await finished
                        writer.write_attempt(house_id, model, config_id, status=status, rent=rent, response=response)
                        usage = getattr(response, "usage", None)
                        output_tokens = getattr(usage, "completion_tokens", None)
                        exceed = (pause_output_tokens is not None and output_tokens is not None
                                  and output_tokens > pause_output_tokens)
                        if exceed:
                            print(f"{house_id} 已保存：输出 {output_tokens} Token 超过监控阈值 "
                                  f"{pause_output_tokens}，保存正在处理的请求后暂停。", flush=True)
                        failures += rent is None
                        paused = paused or stop or exceed
                        print(f"{house_id}: {status}", flush=True)
                    if paused:
                        break
                print(f"结果：{path}。{name} 还剩 {len(writer.pending_ids(name))} 条待预测")
                return failures == 0 and not paused
            finally:
                writer.workbook.close()
