"""离线验证 Few-shot 控制台入口、固定测试集及提示词边界。"""
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _01_config import MODEL_ALIASES
from _02_src._01_data_loader import ID_COLUMN
from _03_experiments._02_run_few_shot import prepare_few_shot, run_few_shot_experiment
from _03_experiments import _02_run_few_shot as few_experiment
from _03_experiments import _01_run_zero_shot as zero_experiment
from _02_src._05_result_writer import ResultWriter
from _01_config import MODELS
from _02_src._03_prompt_builder import build_prompt, format_property
from _05_tests import _07_generate_few_shot_test_results as integration
import _03_main as main_entry


class TestFewShot(unittest.IsolatedAsyncioTestCase):
    def test_fixed_split_and_prompts(self):
        train, test = integration.load_synthetic_splits()
        self.assertEqual((len(train), len(test)), (30, 20))
        self.assertFalse(set(train[ID_COLUMN]) & set(test[ID_COLUMN]))
        for shots in (1, 5, 10, 20):
            data, prompts = prepare_few_shot("北京", train, test, shots=shots)
            self.assertEqual(list(prompts), list(data[ID_COLUMN]))
            for prompt in prompts.values():
                self.assertEqual(prompt.count("真实月租金："), shots)
                self.assertNotIn("真实月租金：", prompt.split("\n\n")[-1])
            self.assertEqual(prompts, prepare_few_shot("北京", train, test, shots=shots)[1])

    def test_feature_presence_and_unknown_semantics(self):
        _, test = integration.load_synthetic_splits()
        row = test.iloc[0].to_dict()
        row.update({"区县级": "测试区", "wgs84_lng": 116.123456,
                    "wgs84_lat": 39.654321, "电梯": "无", "燃气": "无",
                    "看房": "需提前预约", "租期": "暂无数据", "入住": "随时入住",
                    "标签": "押一付一,独立阳台,公寓", "配套设置": "天然气,暖气,宽带",
                    "租金": 987654321})
        zh = format_property(row, "zh")
        for expected in ("测试区", "116.123456", "39.654321", "电梯：无",
                         "燃气：无", "记录不一致", "地铁情况：未知",
                         "装修情况：未知", "租期：未知", "看房：需提前预约",
                         "入住：随时入住", "暖气", "宽带", "独立阳台", "公寓",
                         "未列出的设施情况未知"):
            self.assertIn(expected, zh)
        for excluded in ("押一付一", "没有冰箱", "987654321"):
            self.assertNotIn(excluded, zh)
        row.update({"电梯": "有", "燃气": "有", "标签": "精装,近地铁",
                    "配套设置": "床"})
        zh = format_property(row, "zh")
        for expected in ("电梯：有", "燃气：有", "装修情况：精装修", "地铁情况：近地铁"):
            self.assertIn(expected, zh)
        self.assertNotIn("记录不一致", zh)
        en = format_property(row, "en")
        for expected in ("116.123456", "39.654321", "Elevator: yes", "Gas supply: yes",
                         "appointment required", "Unlisted amenities are unknown"):
            self.assertIn(expected, en)
        examples, _ = integration.load_synthetic_splits()
        prompt = build_prompt("北京", row, examples=[examples.iloc[0]], language="zh")
        self.assertEqual(prompt.count("WGS84经度："), 2)
        self.assertNotIn("987654321", prompt)

    async def test_all_shots_default_order_and_pause(self):
        with (
            patch.object(few_experiment, "run_few_shot_experiment", new_callable=AsyncMock, return_value=True) as stage,
            redirect_stdout(StringIO()),
        ):
            self.assertTrue(await run_few_shot_experiment(model_names=["model"], concurrency=80))
            self.assertEqual([c.kwargs["shots"] for c in stage.await_args_list], [1, 5, 10, 20])
            self.assertTrue(all(c.kwargs["concurrency"] == 80 for c in stage.await_args_list))
            stage.reset_mock()
            stage.side_effect = [True, False]
            self.assertFalse(await run_few_shot_experiment())
            self.assertEqual([c.kwargs["shots"] for c in stage.await_args_list], [1, 5])

    async def test_progress_resumes_and_counts_all_rounds(self):
        model = MODELS[0]
        name = model["name"]
        ids = ["fixture-1", "fixture-2", "fixture-3"]
        data = pd.DataFrame({ID_COLUMN: ids, "租金": [2000, 3000, 4000]})
        prompts = {i: f"虚构提示词 {i}" for i in ids}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            # 第一轮 Excel 已保存一条；SQLite 还含未导出的一条及失败记录。
            writer = ResultWriter("北京", data, shots=1, strategy="random", results_dir=root,
                                  prompts=prompts, journal=True)
            writer.write_attempt(ids[0], model, "fixture", status="成功", rent=2100)
            writer.save()
            writer.write_attempt(ids[1], model, "fixture", status="成功", rent=3100)
            writer.write_attempt(ids[2], model, "fixture", status="HTTP 400")
            writer.workbook.close()
            # 后续轮也有历史成功值：总体进度必须计入。
            writer = ResultWriter("北京", data, shots=5, strategy="random", results_dir=root,
                                  prompts=prompts, journal=True)
            writer.write_attempt(ids[0], model, "fixture", status="成功", rent=2200)
            writer.save()
            writer.workbook.close()
            progress = few_experiment._batch_progress(root, [name], ["北京"], (3, 3, 3))
            self.assertEqual(progress.saved, {1: 2, 5: 1, 10: 0, 20: 0})
            self.assertIn("总进度 3/12", progress.summary(1))
            response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                                       message=SimpleNamespace(content="4100"))],
                                       usage=None, model=model["model"], id=None)
            with (
                patch.object(ResultWriter, "check_run_config"),
                patch.object(zero_experiment, "create_client", return_value=MagicMock(base_url=model["base_url"])),
                patch.object(zero_experiment, "predict_rent_with_retry", new_callable=AsyncMock, return_value=response) as predict,
                redirect_stdout(StringIO()) as console,
            ):
                self.assertTrue(await zero_experiment.run_prepared_zero_shot(
                    {"北京": (data, prompts)}, [model], shots=1, strategy="random",
                    results_dir=root, concurrency=1, progress=progress,
                ))
            self.assertEqual(predict.await_count, 1)
            self.assertIn(f"[1-shot] 北京 / {name} 已保存 3/3 条", console.getvalue())
            self.assertIn("本轮 3/3 | 总进度 4/12", console.getvalue())
            self.assertEqual(progress.saved, {1: 3, 5: 1, 10: 0, 20: 0})

    async def test_synthetic_defaults_to_all_shots(self):
        with (
            patch.object(integration, "run_few_shot", new_callable=AsyncMock, return_value=True) as stage,
            redirect_stdout(StringIO()),
        ):
            self.assertTrue(await integration.generate_few_shot_test_results())
        self.assertEqual([c.kwargs["shots"] for c in stage.await_args_list], [1, 5, 10, 20])

    async def test_integration_same_full_test_set(self):
        with (
            patch.object(integration, "run_prepared_zero_shot", new_callable=AsyncMock, return_value=True) as zero,
            patch.object(integration, "run_few_shot", new_callable=AsyncMock, return_value=True) as few,
            redirect_stdout(StringIO()),
        ):
            await integration.generate_few_shot_test_results(shots=0)
            await integration.generate_few_shot_test_results(shots=5)
        zero_data = zero.await_args.args[0]["北京"][0]
        few_data = few.await_args.args[2]
        self.assertEqual(len(zero_data), 20)
        self.assertEqual(list(zero_data[ID_COLUMN]), list(few_data[ID_COLUMN]))
        self.assertEqual(few.await_args.kwargs["shots"], 5)


class TestFewShotCommand(unittest.TestCase):
    def test_interactive_few_shot(self):
        with (
            patch("builtins.input", side_effect=["--models deepseek --shots 3", "--models deepseek --shots 5"]) as prompt,
            patch.object(main_entry, "run_few_shot_experiment", new_callable=AsyncMock, return_value=True) as run,
            redirect_stdout(StringIO()), redirect_stderr(StringIO()),
        ):
            self.assertEqual(main_entry.main([], few_shot_only=True), 0)
        self.assertEqual(prompt.call_count, 2)
        self.assertEqual(run.await_args.kwargs["shots"], 5)
        self.assertIsNone(run.await_args.kwargs["limit"])
        self.assertEqual(run.await_args.kwargs["model_names"], [MODEL_ALIASES["deepseek"]["name"]])

    def test_default_shots_cli(self):
        with (
            patch.object(main_entry, "run_few_shot_experiment", new_callable=AsyncMock, return_value=True) as run,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(main_entry.main(["few-shot", "--models", "glm"]), 0)
            self.assertIsNone(run.await_args.kwargs["shots"])

    def test_integration_console(self):
        with (
            patch("builtins.input", return_value="--models deepseek --shots 20"),
            patch.object(integration, "generate_few_shot_test_results", new_callable=AsyncMock, return_value=True) as run,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(integration.main([]), 0)
        self.assertEqual(run.await_args.kwargs["shots"], 20)
        self.assertNotIn("limit", run.await_args.kwargs)


if __name__ == "__main__":
    unittest.main()
