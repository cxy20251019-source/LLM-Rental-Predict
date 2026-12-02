"""离线验证正式 zero-shot 的三集边界与断点续跑。"""

import asyncio
import sys
from collections import Counter
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
from openpyxl import Workbook, load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _03_main as main_entry
from _01_config import CITIES, CITY_DIRS, CONCURRENCY, MAX_MODEL_CONCURRENCY, MAX_RETRIES, MODEL_CONCURRENCY_CAPS, MODELS, SPLITS
from _02_src._01_data_loader import load_data
from _02_src._05_result_writer import ResultWriter
from _03_experiments import _01_run_zero_shot as zero_shot


def _create_fixture(path):
    features = {
        "房屋类型": "1室1厅1卫", "标签": "精装", "租赁方式": "整租", "面积": "45㎡",
        "楼层": "低楼层/12层", "用电": "民电", "用水": "民水", "采暖": "集中供暖",
        "朝向": "南", "电梯": "有", "配套设置": "空调,床",
        "区县级": "测试区", "wgs84_lng": 116.4, "wgs84_lat": 39.9,
        "燃气": "有", "看房": "随时可看", "租期": "1年", "入住": "随时入住",
    }
    workbook = Workbook()
    workbook.remove(workbook.active)
    try:
        for city in CITIES:
            for split, suffix in SPLITS.items():
                marker = f"{split.upper()}-ONLY"
                row = {
                    "房源编号": f"{CITY_DIRS[city]}-{marker}",
                    "租金": 98273,
                    "标题": f"整租·{marker}小区 1室1厅 南",
                    **features,
                }
                sheet = workbook.create_sheet(f"{city}_{suffix}")
                sheet.append(list(row))
                sheet.append(list(row.values()))
        workbook.save(path)
    finally:
        workbook.close()


class TestZeroShot(unittest.IsolatedAsyncioTestCase):
    async def test_each_model_has_independent_concurrency(self):
        # 五模型各五条房源必须同时进入模拟请求，旧全局限流会超时。
        with TemporaryDirectory() as directory:
            results = Path(directory) / "results"
            ids = [f"synthetic-{i}" for i in range(5)]
            data = pd.DataFrame({"房源编号": ids, "租金": [2500] * len(ids)})
            prompts = {house_id: f"虚构房源 {house_id}" for house_id in ids}
            active = Counter()
            peak = Counter()
            total_peak = 0
            release = asyncio.Event()

            async def predict(client, model, prompt, **kwargs):
                nonlocal total_peak
                name = model["name"]
                active[name] += 1
                peak[name] = max(peak[name], active[name])
                total_peak = max(total_peak, sum(active.values()))
                if sum(active.values()) == len(MODELS) * 5:
                    release.set()
                try:
                    await release.wait()
                    return SimpleNamespace(
                        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="3500"))],
                        usage=None, model=model["model"], id=None,
                    )
                finally:
                    active[name] -= 1

            with (
                patch.object(zero_shot, "create_client", side_effect=lambda model: MagicMock(base_url=model["base_url"])),
                patch.object(zero_shot, "predict_rent_with_retry", side_effect=predict) as mock_predict,
                redirect_stdout(StringIO()),
            ):
                self.assertTrue(await asyncio.wait_for(zero_shot.run_prepared_zero_shot(
                    {"北京": (data, prompts)}, MODELS, results_dir=results, concurrency=5,
                ), timeout=10))
            self.assertEqual(total_peak, 25)
            self.assertEqual(dict(peak), {model["name"]: 5 for model in MODELS})
            self.assertEqual(mock_predict.await_count, 25)
            book = load_workbook(results / "predictions" / "Beijing" / "0_shot.xlsx", read_only=True)
            try:
                self.assertEqual(book["attempts"].max_row, 26)
                for row in list(book["predictions"].values)[1:]:
                    self.assertEqual(row[2:7], (3500,) * 5)
            finally:
                book.close()

    async def test_completed_model_releases_budget_to_remaining_model(self):
        with TemporaryDirectory() as directory:
            results = Path(directory) / "results"
            models = MODELS[:2]
            first, second = (model["name"] for model in models)
            ids = [f"synthetic-{i}" for i in range(8)]
            data = pd.DataFrame({"房源编号": ids, "租金": [2500] * len(ids)})
            prompts = {house_id: f"虚构房源 {house_id}" for house_id in ids}
            # 第一个模型只剩两条，第二个模型还剩八条。
            writer = ResultWriter("北京", data, results_dir=results, prompts=prompts)
            try:
                for house_id in ids[:-2]:
                    writer.write_prediction(house_id, first, 3000)
            finally:
                writer.workbook.close()

            released = asyncio.Event()
            expanded = asyncio.Event()
            active = Counter()
            peak = Counter()
            calls = Counter()
            total_peak = 0
            finish = zero_shot.ConcurrencyBudget.finish

            def observe_finish(budget, name):
                finish(budget, name)
                if name == first:
                    released.set()

            async def predict(client, model, prompt, **kwargs):
                nonlocal total_peak
                name = model["name"]
                active[name] += 1
                calls[name] += 1
                peak[name] = max(peak[name], active[name])
                total_peak = max(total_peak, sum(active.values()))
                try:
                    if name == second:
                        # 旧请求仍在途时，模型退出应立即唤醒调度器并扩容。
                        if active[second] == 4:
                            expanded.set()
                        await released.wait()
                        await expanded.wait()
                    await asyncio.sleep(0)
                    return SimpleNamespace(
                        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="3500"))],
                        usage=None, model=model["model"], id=None,
                    )
                finally:
                    active[name] -= 1

            with (
                patch.object(zero_shot.ConcurrencyBudget, "finish", observe_finish),
                patch.object(zero_shot, "create_client", side_effect=lambda model: MagicMock(base_url=model["base_url"])),
                patch.object(zero_shot, "predict_rent_with_retry", side_effect=predict),
                redirect_stdout(StringIO()),
            ):
                self.assertTrue(await asyncio.wait_for(zero_shot.run_prepared_zero_shot(
                    {"北京": (data, prompts)}, models, results_dir=results, concurrency=2,
                ), timeout=10))
            self.assertEqual(calls, {first: 2, second: 8})
            self.assertEqual(peak[first], 2)
            self.assertEqual(peak[second], 4)
            self.assertLessEqual(total_peak, 4)

    async def test_rolling_refills_before_slow_request_finishes(self):
        with TemporaryDirectory() as directory:
            ids = [f"rolling-{i}" for i in range(6)]
            data = pd.DataFrame({"房源编号": ids, "租金": [2500] * len(ids)})
            prompts = {key: key for key in ids}
            release_slow = asyncio.Event()
            calls = []
            active = 0
            peak = 0

            async def predict(client, model, prompt, **kwargs):
                nonlocal active, peak
                calls.append(prompt)
                active += 1
                peak = max(peak, active)
                try:
                    if prompt == ids[0]:
                        await release_slow.wait()
                    if prompt == ids[2]:
                        # 第三个请求必须在第一个请求完成前开始，否则旧分批机制会死锁。
                        release_slow.set()
                    await asyncio.sleep(0)
                    return SimpleNamespace(
                        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="3500"))],
                        usage=None, model=model["model"], id=None,
                    )
                finally:
                    active -= 1

            with (
                patch.object(zero_shot, "create_client", return_value=MagicMock()),
                patch.object(zero_shot, "predict_rent_with_retry", side_effect=predict),
                redirect_stdout(StringIO()),
            ):
                self.assertTrue(await asyncio.wait_for(zero_shot.run_prepared_zero_shot(
                    {"北京": (data, prompts)}, MODELS[:1], results_dir=Path(directory), concurrency=2,
                ), timeout=10))
            self.assertCountEqual(calls, ids)
            self.assertEqual(peak, 2)

    async def test_rolling_pause_drains_in_flight_without_refill(self):
        with TemporaryDirectory() as directory:
            ids = [f"pause-{i}" for i in range(5)]
            data = pd.DataFrame({"房源编号": ids, "租金": [2500] * len(ids)})
            prompts = {key: key for key in ids}
            calls = []

            async def predict(client, model, prompt, **kwargs):
                calls.append(prompt)
                await asyncio.sleep(0)
                return SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="3500"))],
                    usage=SimpleNamespace(completion_tokens=100 if prompt == ids[0] else 1),
                    model=model["model"], id=None,
                )

            with (
                patch.object(zero_shot, "create_client", return_value=MagicMock()),
                patch.object(zero_shot, "predict_rent_with_retry", side_effect=predict),
                redirect_stdout(StringIO()),
            ):
                self.assertFalse(await asyncio.wait_for(zero_shot.run_prepared_zero_shot(
                    {"北京": (data, prompts)}, MODELS[:1], results_dir=Path(directory),
                    concurrency=2, pause_output_tokens=50,
                ), timeout=10))
            self.assertCountEqual(calls, ids[:2])
            book = load_workbook(Path(directory) / "predictions/Beijing/0_shot.xlsx", read_only=True)
            try:
                self.assertEqual(book["attempts"].max_row, 3)
            finally:
                book.close()

    async def test_default_budget_and_hard_model_cap(self):
        self.assertEqual(MAX_MODEL_CONCURRENCY, 80)
        model_caps = {"GPT-5.6-Sol": 30, "GLM-5.3-Flash": 30, "Hy4": 30}
        self.assertEqual(MODEL_CONCURRENCY_CAPS, model_caps)
        names = [model["name"] for model in MODELS]
        release_order = [name for name in names if name not in model_caps] + list(model_caps)
        for initial in (CONCURRENCY, 80):
            budget = zero_shot.ConcurrencyBudget(names, initial)
            self.assertEqual(budget.total, 5 * initial)
            for name in release_order:
                shares = budget.allocations()
                limits = {active: model_caps.get(active, MAX_MODEL_CONCURRENCY) for active in shares}
                for active, share in shares.items():
                    self.assertLessEqual(share, limits[active])
                    self.assertGreaterEqual(share, 1)
                self.assertEqual(sum(shares.values()), min(budget.total, sum(limits.values())))
                budget.finish(name)
        for name, cap in model_caps.items():
            self.assertEqual(zero_shot.ConcurrencyBudget([name], 80).share(name), cap)
            self.assertEqual(zero_shot.ConcurrencyBudget([name], 5).share(name), 5)
        with self.assertRaises(ValueError):
            zero_shot.ConcurrencyBudget(names, 81)

    async def test_budget_distributes_remainder_and_preserves_total(self):
        names = [model["name"] for model in MODELS]
        budget = zero_shot.ConcurrencyBudget(names, 5)
        for count in range(5, 0, -1):
            shares = [budget.share(name) for name in budget.active]
            self.assertEqual(len(shares), count)
            self.assertEqual(sum(shares), 25)
            self.assertLessEqual(max(shares) - min(shares), 1)
            budget.finish(budget.active[0])
        self.assertEqual(budget.active, [])

    async def test_only_selected_cities_and_models_fill_blank_predictions(self):
        with TemporaryDirectory() as directory:
            dataset = Path(directory) / "splits.xlsx"
            results = Path(directory) / "results"
            _create_fixture(dataset)
            first_model, other_model, second_model = (model["name"] for model in MODELS[:3])
            selected = (first_model, second_model)
            selected_cities = ("北京", "西安")
            data = load_data("北京", "test", path=dataset)
            writer = ResultWriter("北京", data, shots=0, results_dir=results)
            try:
                writer.write_prediction("Beijing-TEST-ONLY", first_model, 5200)
                writer.write_prediction("Beijing-TEST-ONLY", other_model, 4200)
            finally:
                writer.workbook.close()

            predict = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="3500"))], usage=None, model="mock", id=None))
            with (
                patch.object(pd, "read_excel", wraps=pd.read_excel) as read_excel,
                patch.object(zero_shot, "create_client", return_value=MagicMock()) as create_client,
                patch.object(zero_shot, "predict_rent_with_retry", predict),
                redirect_stdout(StringIO()),
            ):
                self.assertTrue(await zero_shot.run_zero_shot(
                    data_path=dataset, results_dir=results, model_names=selected, cities=selected_cities, expected_sizes=(1, 1, 1),
                ))
            self.assertEqual([call.kwargs["sheet_name"] for call in read_excel.call_args_list], [f"{city}_{suffix}" for city in selected_cities for suffix in SPLITS.values()])
            self.assertCountEqual([call.args[0]["name"] for call in create_client.call_args_list], selected)
            self.assertCountEqual(
                [call.args[1]["name"] for call in predict.await_args_list],
                [first_model] * (len(selected_cities) - 1) + [second_model] * len(selected_cities),
            )

            self.assertFalse((results / "predictions" / "Shanghai").exists())
            for city in selected_cities:
                city_dir = CITY_DIRS[city]
                expected = dict.fromkeys(selected, 3500)
                if city_dir == "Beijing":
                    expected.update({first_model: 5200, other_model: 4200})
                path = results / "predictions" / city_dir / "0_shot.xlsx"
                workbook = load_workbook(path, read_only=True)
                try:
                    values = list(workbook.active.values)[1]
                    self.assertEqual(values[2:2 + len(MODELS)], tuple(expected.get(model["name"]) for model in MODELS))
                finally:
                    workbook.close()

    async def test_cross_split_duplicate_stops_before_predictions(self):
        with TemporaryDirectory() as directory:
            dataset = Path(directory) / "splits.xlsx"
            _create_fixture(dataset)
            workbook = load_workbook(dataset)
            workbook["北京_训练"]["A2"] = workbook["北京_测试"]["A2"].value
            workbook.save(dataset)
            workbook.close()
            with patch.object(zero_shot, "create_client") as create_client:
                with self.assertRaisesRegex(ValueError, "跨集重叠"):
                    await zero_shot.run_zero_shot(data_path=dataset, results_dir=Path(directory) / "out",
                                                 expected_sizes=(1, 1, 1))
                create_client.assert_not_called()

    async def test_missing_test_sheet_stops_before_predictions(self):
        with TemporaryDirectory() as directory:
            dataset = Path(directory) / "splits.xlsx"
            results = Path(directory) / "results"
            _create_fixture(dataset)
            workbook = load_workbook(dataset)
            try:
                del workbook["西安_测试"]
                workbook.save(dataset)
            finally:
                workbook.close()

            with patch.object(zero_shot, "create_client") as create_client:
                with self.assertRaisesRegex(ValueError, "西安_测试"):
                    await zero_shot.run_zero_shot(data_path=dataset, results_dir=results, expected_sizes=(1, 1, 1))
                create_client.assert_not_called()
            self.assertFalse(results.exists())

    async def test_only_test_rows_are_predicted(self):
        with TemporaryDirectory() as directory:
            dataset = Path(directory) / "splits.xlsx"
            results = Path(directory) / "results"
            _create_fixture(dataset)
            client = MagicMock()
            predict = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="3500"))], usage=None, model="mock", id=None))
            with (
                patch.object(pd, "read_excel", wraps=pd.read_excel) as read_excel,
                patch.object(zero_shot, "create_client", return_value=client) as create_client,
                patch.object(zero_shot, "predict_rent_with_retry", predict),
            ):
                expected_sheets = [f"{city}_{suffix}" for city in CITIES for suffix in SPLITS.values()]
                await zero_shot.run_zero_shot(data_path=dataset, results_dir=results, dry_run=True, expected_sizes=(1, 1, 1))
                self.assertEqual([call.kwargs["sheet_name"] for call in read_excel.call_args_list], expected_sheets)
                self.assertFalse(results.exists())
                create_client.assert_not_called()
                predict.assert_not_awaited()

                read_excel.reset_mock()
                console = StringIO()
                with redirect_stdout(console):
                    self.assertTrue(await zero_shot.run_zero_shot(data_path=dataset, results_dir=results, expected_sizes=(1, 1, 1)))
                progress = console.getvalue()
                for city in CITIES:
                    for model in MODELS:
                        label = f"{city} / {model['name']}"
                        self.assertIn(f"{label} 开始预测，已保存 0/1 条", progress)
                        self.assertIn(f"{label} 已保存 1/1 条", progress)
                self.assertIn("Zero-shot 本轮所选任务已完成", progress)
                self.assertEqual([call.kwargs["sheet_name"] for call in read_excel.call_args_list], expected_sheets)
                self.assertEqual(predict.await_count, len(CITIES) * len(MODELS))
                for call in predict.await_args_list:
                    prompt = call.args[2]
                    self.assertIn("TEST-ONLY小区", prompt)
                    for excluded in ("TRAIN-ONLY", "VALIDATION-ONLY", "参考房源", "98273"):
                        self.assertNotIn(excluded, prompt)

                for city_dir in CITY_DIRS.values():
                    path = results / "predictions" / city_dir / "0_shot.xlsx"
                    workbook = load_workbook(path, read_only=True)
                    try:
                        rows = [row[:-1] for row in list(workbook.active.values)[1:]]
                        self.assertEqual(rows, [(f"{city_dir}-TEST-ONLY", 98273) + (3500,) * len(MODELS)])
                    finally:
                        workbook.close()

                predict.reset_mock()
                create_client.reset_mock()
                self.assertTrue(await zero_shot.run_zero_shot(data_path=dataset, results_dir=results, expected_sizes=(1, 1, 1)))
                create_client.assert_not_called()
                predict.assert_not_awaited()


class TestZeroShotCommand(unittest.TestCase):
    def test_direct_run_explains_parameters_before_prompting_and_retries_invalid_input(self):
        console = StringIO()
        entered = iter(("--models qwen --city 成都 --dry-run", "--models qwen --city 北京 --dry-run"))

        def read_input(_):
            self.assertIn("模型简称与实际模型", console.getvalue())
            self.assertIn("--models qwen --city 北京 --dry-run", console.getvalue())
            return next(entered)

        with (
            patch("builtins.input", side_effect=read_input) as prompt,
            patch.object(main_entry, "run_zero_shot", new_callable=AsyncMock, return_value=True) as run,
            redirect_stdout(console),
            redirect_stderr(StringIO()),
        ):
            self.assertEqual(main_entry.main([], zero_shot_only=True), 0)

        self.assertEqual(prompt.call_count, 2)
        qwen = next(model["name"] for model in MODELS if model["api_key_env"] == "QWEN_API_KEY")
        run.assert_awaited_once_with(model_names=[qwen], cities=["北京"], dry_run=True,
                                     limit=None, concurrency=CONCURRENCY, max_retries=MAX_RETRIES,
                                     pause_output_tokens=None, timeout_seconds=None)

    def test_blank_console_input_exits_before_prediction(self):
        with (
            patch("builtins.input", return_value=""),
            patch.object(main_entry, "run_zero_shot", new_callable=AsyncMock) as run,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(main_entry.main([], zero_shot_only=True), 0)
            run.assert_not_called()

    def test_formal_command_requires_model_selection(self):
        with (
            patch.object(sys, "argv", ["_03_main.py", "zero-shot"]),
            patch.object(main_entry, "run_zero_shot", new_callable=AsyncMock) as run,
            redirect_stderr(StringIO()),
        ):
            with self.assertRaises(SystemExit) as error:
                main_entry.main()
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()
