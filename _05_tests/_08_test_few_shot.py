"""离线验证 Few-shot 控制台入口、固定测试集及提示词边界。"""
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _01_config import MODEL_ALIASES
from _02_src._01_data_loader import ID_COLUMN
from _03_experiments._02_run_few_shot import prepare_few_shot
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
            patch("builtins.input", side_effect=["--models deepseek", "--models deepseek --shots 5"]) as prompt,
            patch.object(main_entry, "run_few_shot_experiment", new_callable=AsyncMock, return_value=True) as run,
            redirect_stdout(StringIO()), redirect_stderr(StringIO()),
        ):
            self.assertEqual(main_entry.main([], few_shot_only=True), 0)
        self.assertEqual(prompt.call_count, 2)
        self.assertEqual(run.await_args.kwargs["shots"], 5)
        self.assertIsNone(run.await_args.kwargs["limit"])
        self.assertEqual(run.await_args.kwargs["model_names"], [MODEL_ALIASES["deepseek"]["name"]])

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
