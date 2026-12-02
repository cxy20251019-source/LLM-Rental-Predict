"""三城正式 Zero-shot 与虚构联调共用的执行流程。"""
import asyncio
import hashlib
import json
import os
import re
import sys
from collections.abc import Collection
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _03_main import main
    raise SystemExit(main(sys.argv[1:], zero_shot_only=True))

from openai import APIError, APIStatusError

from _01_config import CITIES, CONCURRENCY, DATA_PATH, FEATURE_COLUMNS, MAX_MODEL_CONCURRENCY, MAX_RETRIES, MODEL_CONCURRENCY_CAPS, MODELS, RESULTS_DIR
from _02_src._01_data_loader import ID_COLUMN, load_city_data, split_data
from _02_src._03_prompt_builder import build_prompt
from _02_src._04_llm_client import StreamInterruptedError, create_client, format_api_error, parse_completion, predict_rent_with_retry
from _02_src._05_result_writer import ResultWriter, result_path


def prepare_city(city, data_path=DATA_PATH, *, expected_sizes=(1200, 400, 400)):
    """先检查原有划分和跨集 ID；只用测试集特征构建提示词。"""
    frames = load_city_data(city, data_path)
    all_ids = set()
    for name, frame, expected in zip(("训练", "验证", "测试"), frames, expected_sizes, strict=True):
        ids = frame[ID_COLUMN]
        if len(ids) != expected or ids.isna().any() or ids.str.strip().eq("").any():
            raise ValueError(f"{city}_{name} 应有 {expected} 条带编号的房源")
        group = set(ids)
        if len(group) != expected or all_ids.intersection(group):
            raise ValueError(f"{city}_{name} 存在重复或跨集重叠的房源编号")
        all_ids.update(group)
    data = frames[2]
    features, _, ids = split_data(data, list(FEATURE_COLUMNS))
    prompts = {}
    for house_id, row in zip(ids, features.to_dict(orient="records"), strict=True):
        prompt = build_prompt(city, row, examples=None)
        property_text = prompt.split("\n\n", 1)[-1]
        if house_id in property_text or re.search(
            r"https?://|[¥￥]\s*[\d０-９]|[\d０-９][\d０-９,.，]*\s*(?:千|万)?\s*(?:元|块)|"
            r"(?:租金|月租|押金|服务费|中介费)\s*[:：=]?\s*[\d０-９]",
            property_text, re.IGNORECASE,
        ):
            raise ValueError(f"{city} 房源 {house_id} 的描述疑似包含编号、链接或价格")
        prompts[house_id] = prompt
    return data, prompts


@contextmanager
def result_lock(path):
    """跨进程独占同一结果文件；进程退出后操作系统释放锁。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock.log").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("结果表正在被另一个实验写入，请勿同时运行同一城市") from exc
        yield


def _record_failure(log_path, model_name, stage, status, *, city=None, house_id=None):
    print(f"{model_name} {city or ''} {house_id or ''} {stage}失败（{status}）", flush=True)
    if log_path is None:
        return
    entry = {"time": datetime.now(timezone.utc).isoformat(), "model": model_name,
             "city": city, "house_id": house_id, "stage": stage, "status": status}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")


class PredictionProgress:
    """当前轮与跨轮累计的成功预测数；仅用于显示，不参与调度。"""

    def __init__(self, totals, saved=None):
        self.totals = dict(totals)
        self.saved = dict.fromkeys(self.totals, 0)
        if saved is not None:
            self.saved.update(saved)

    def reset_round(self, shots, total, saved):
        self.totals[shots] = total
        self.saved[shots] = saved

    def record_success(self, shots):
        self.saved[shots] += 1

    def summary(self, shots):
        text = f"本轮 {self.saved[shots]}/{self.totals[shots]}"
        if len(self.totals) > 1:
            done, total = sum(self.saved.values()), sum(self.totals.values())
            text += f" | 总进度 {done}/{total}（{done / total:.1%}）" if total else " | 总进度 0/0"
        return text


class ConcurrencyBudget:
    """固定总额度，按仍在运行的模型平均分配；模型退出时释放其份额。"""

    def __init__(self, names, initial_per_model):
        self.active = list(names)
        if (not self.active or len(set(self.active)) != len(self.active)
                or not 1 <= initial_per_model <= MAX_MODEL_CONCURRENCY):
            raise ValueError(f"并发预算要求模型唯一且初始额度在 1–{MAX_MODEL_CONCURRENCY} 内")
        self.total = len(self.active) * initial_per_model
        self.slots = asyncio.Semaphore(self.total)
        self.changed = asyncio.Event()

    def share(self, name):
        return self.allocations()[name]

    def allocations(self):
        """逐轮公平分配，达到专属上限的模型退出分配，余量给其他模型。"""
        shares = dict.fromkeys(self.active, 0)
        remaining = self.total
        while remaining:
            eligible = [name for name in self.active
                        if shares[name] < MODEL_CONCURRENCY_CAPS.get(name, MAX_MODEL_CONCURRENCY)]
            if not eligible:
                break
            for name in eligible:
                if not remaining:
                    break
                shares[name] += 1
                remaining -= 1
        return shares

    def finish(self, name):
        self.active.remove(name)
        # 广播额度变化；每个剩余调度器都可立即补充任务。
        previous = self.changed
        self.changed = asyncio.Event()
        previous.set()
        if self.active:
            allocation = "、".join(f"{model}={self.share(model)}" for model in self.active)
            print(f"{name} 退出本轮，重新分配并发额度：{allocation}", flush=True)


async def _run_model(model, city_runs, log_path, *, budget, limit,
                     max_retries, timeout_seconds, pause_output_tokens, shots=0, progress=None):
    shot_label = f"[{shots}-shot]" if shots else "[Zero-shot]"
    name = model["name"]
    pending = [(city, writer, prompts, writer.pending_ids(name)[:limit])
               for city, (writer, prompts) in city_runs.items()]
    if not any(ids for _, _, _, ids in pending):
        return True
    try:
        client = create_client(model) if timeout_seconds is None else create_client(model, timeout_seconds=timeout_seconds)
    except ValueError:
        _record_failure(log_path, name, f"{shot_label} API 配置", "未配置密钥或地址")
        return False

    async def request(house_id, prompts, writer):
        response = None
        rent = None
        stop = False
        try:
            async with budget.slots:
                response = await predict_rent_with_retry(
                    client, model, prompts[house_id], return_completion=True, max_retries=max_retries,
                )
            rent, status = parse_completion(response), "成功"
        except APIStatusError as exc:
            status = format_api_error(exc, api_key=getattr(client, "api_key", None), prompt=prompts[house_id])
            stop = True
        except (APIError, StreamInterruptedError) as exc:
            status, stop = type(exc).__name__, True
        except ValueError as exc:
            status, stop = (f"输出无效：{exc}" if response is not None else "请求无效"), response is None
        # 响应一到达就持久化；不等待调度器消费，也不在请求期间写 Excel。
        writer.write_attempt(house_id, model, config_id, status=status, rent=rent, response=response)
        return house_id, response, rent, status, stop

    complete = True
    async with client:
        settings = (model["model"], str(client.base_url).rstrip("/"), model["request_options"])
        config_id = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        # 在该模型首次发出请求之前检查所有所选城市的历史配置。
        for _, writer, _, _ in pending:
            writer.check_run_config(name, config_id)
        for city, writer, prompts, ids in pending:
            if not ids:
                continue
            total = len(prompts)
            saved = total - len(writer.pending_ids(name))
            label = f"{shot_label} {city} / {name}"
            print(f"{label} 开始预测，已保存 {saved}/{total} 条", flush=True)
            offset = 0
            paused = False
            in_flight = set()
            budget_waiter = None
            try:
                while in_flight or (not paused and offset < len(ids)):
                    # 已完成任务先处理，再补满额度。停止条件触发后只回收已发出的请求。
                    while not paused and offset < len(ids) and len(in_flight) < budget.share(name):
                        in_flight.add(asyncio.create_task(request(ids[offset], prompts, writer)))
                        offset += 1

                    if not in_flight:
                        break
                    waiting = set(in_flight)
                    if not paused and offset < len(ids):
                        # 即使所有请求仍在等待，其他模型退出也能唤醒本调度器扩容。
                        budget_waiter = asyncio.create_task(budget.changed.wait())
                        waiting.add(budget_waiter)
                    await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                    if budget_waiter is not None:
                        budget_waiter.cancel()
                        await asyncio.gather(budget_waiter, return_exceptions=True)
                        budget_waiter = None

                    finished = {task for task in in_flight if task.done()}
                    for task in finished:
                        house_id, response, rent, status, stop = task.result()
                        in_flight.remove(task)
                        if rent is None:
                            complete = False
                            _record_failure(log_path, name, f"{shot_label} 预测", status, city=city, house_id=house_id)
                        else:
                            saved += 1
                            if progress is not None:
                                progress.record_success(shots)
                            suffix = f" | {progress.summary(shots)}" if progress is not None else ""
                            print(f"{label} 已保存 {saved}/{total} 条{suffix}", flush=True)
                        output_tokens = getattr(getattr(response, "usage", None), "completion_tokens", None)
                        exceed = (pause_output_tokens is not None and output_tokens is not None
                                  and output_tokens > pause_output_tokens)
                        if exceed:
                            print(f"{label} 输出 {output_tokens} Token 超阈值，停止派发并等待在途请求后暂停该模型", flush=True)
                        paused = paused or stop or exceed
                if paused:
                    return False
            finally:
                remaining = list(in_flight)
                if budget_waiter is not None:
                    remaining.append(budget_waiter)
                for task in remaining:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*remaining, return_exceptions=True)
    return complete


async def run_prepared_zero_shot(prepared, models, *, results_dir=RESULTS_DIR, test_layout=False,
                                 limit=None, concurrency=CONCURRENCY, max_retries=MAX_RETRIES,
                                 pause_output_tokens=None, timeout_seconds=None, shots=0, strategy=None, progress=None):
    """共享执行器：兼容 zero-shot 与 few-shot；保留原有并发、重试及续跑逻辑。"""
    models = tuple(models)
    if not prepared or not models:
        raise ValueError("至少选择一个城市和模型")
    if not 1 <= concurrency <= MAX_MODEL_CONCURRENCY or not 0 <= max_retries <= MAX_RETRIES:
        raise ValueError("并发数或重试次数超出配置范围")
    if any(value is not None and value <= 0 for value in (limit, pause_output_tokens, timeout_seconds)):
        raise ValueError("limit、Token 阈值和超时必须为正数")
    budget = ConcurrencyBudget((model["name"] for model in models), concurrency)
    initial = "、".join(f"{name}={share}" for name, share in budget.allocations().items())
    caps = "、".join(f"{name}={cap}" for name, cap in MODEL_CONCURRENCY_CAPS.items())
    print(f"每模型初始预算 {concurrency}，普通模型硬上限 {MAX_MODEL_CONCURRENCY}，独立硬上限 {caps}，"
          f"本轮总并发预算 {budget.total}（滚动并发、动态重分配）：{initial}", flush=True)
    experiment = "zero_shot" if shots == 0 else f"{strategy}_{shots}_shot"
    log_path = None if test_layout else Path(results_dir) / "logs" / f"{experiment}_failures.jsonl"
    city_runs = {}
    tasks = []
    with ExitStack() as locks:
        try:
            for city in prepared:
                locks.enter_context(result_lock(result_path(city, shots=shots, strategy=strategy,
                                                            results_dir=results_dir, test_layout=test_layout)))
            for city, (data, prompts) in prepared.items():
                writer = ResultWriter(city, data, shots=shots, strategy=strategy, split="test", results_dir=results_dir,
                                      test_layout=test_layout, prompts=prompts, journal=True)
                city_runs[city] = writer, prompts
                print(f"{city} 结果表 {writer.path}", flush=True)
            round_total = sum(len(prompts) * len(models) for _, prompts in city_runs.values())
            round_saved = round_total - sum(len(writer.pending_ids(model["name"]))
                                            for writer, _ in city_runs.values() for model in models)
            if progress is None:
                progress = PredictionProgress({shots: round_total})
            progress.reset_round(shots, round_total, round_saved)
            shot_label = f"[{shots}-shot]" if shots else "[Zero-shot]"
            print(f"{shot_label} 开始本轮：{progress.summary(shots)}", flush=True)

            async def run_and_release(model):
                try:
                    return await _run_model(
                        model, city_runs, log_path, budget=budget, limit=limit,
                        max_retries=max_retries, timeout_seconds=timeout_seconds,
                        pause_output_tokens=pause_output_tokens, shots=shots, progress=progress,
                    )
                finally:
                    # _run_model 已等待/清理本模型正在执行的请求，才归还额度。
                    budget.finish(model["name"])

            tasks = [asyncio.create_task(run_and_release(model)) for model in models]
            completed = all(await asyncio.gather(*tasks))
            for city, (writer, prompts) in city_runs.items():
                total = len(prompts) * len(models)
                missing = sum(len(writer.pending_ids(model["name"])) for model in models)
                print(f"{shot_label} {city} 已保存 {total - missing}/{total} 条预测", flush=True)
            label = "Zero-shot" if shots == 0 else f"{strategy} {shots}-shot"
            print(f"{label} 本轮所选任务已完成" if completed else f"{label} 有未完成任务，可续跑", flush=True)
            print(f"{shot_label} 本轮结束：{progress.summary(shots)}", flush=True)
            return completed
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # 所有 API 任务已退出；此时同步导出不会阻塞其他模型的请求。
            for writer, _ in city_runs.values():
                try:
                    writer.save()
                    print(f"Excel 已导出：{writer.path}", flush=True)
                except OSError as exc:
                    print(f"Excel 导出未完成：{exc}。已提交的预测可从 {writer.journal_path} 恢复；"
                          "解决文件访问问题后以原参数续跑即可补导出。", file=sys.stderr, flush=True)
                finally:
                    writer.workbook.close()


async def run_zero_shot(*, data_path=DATA_PATH, results_dir=RESULTS_DIR, dry_run=False,
                        model_names: Collection[str] | None = None, cities: Collection[str] | None = None,
                        limit=None, concurrency=CONCURRENCY, max_retries=MAX_RETRIES,
                        pause_output_tokens=None, timeout_seconds=None, expected_sizes=(1200, 400, 400)):
    """正式实验只预测选定城市的真实测试集；dry_run 不创建客户端或结果表。"""
    names = set(model_names) if model_names is not None else {m["name"] for m in MODELS}
    models = tuple(m for m in MODELS if m["name"] in names)
    requested = set(cities) if cities is not None else set(CITIES)
    selected = tuple(city for city in CITIES if city in requested)
    if not models or len(models) != len(names) or not selected or len(selected) != len(requested):
        raise ValueError("请选择已配置的城市及模型")
    prepared = {city: prepare_city(city, data_path, expected_sizes=expected_sizes) for city in selected}
    print(f"Zero-shot {'本地预检' if dry_run else '正式预测'}：{'、'.join(selected)} / {'、'.join(m['name'] for m in models)}", flush=True)
    for city, (_, prompts) in prepared.items():
        print(f"{city}_测试 {len(prompts)} 条房源", flush=True)
    if dry_run:
        return True
    return await run_prepared_zero_shot(
        prepared, models, results_dir=results_dir, limit=limit, concurrency=concurrency,
        max_retries=max_retries, pause_output_tokens=pause_output_tokens, timeout_seconds=timeout_seconds,
    )
