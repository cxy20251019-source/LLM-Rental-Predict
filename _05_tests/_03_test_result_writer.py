"""使用模拟房源及预测值测试 Excel 写入，不请求任何 API。"""
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from openpyxl import load_workbook

from _01_config import MODELS
from _02_src._05_result_writer import ResultWriter, result_path


@contextmanager
def load_workbook_context(path):
    workbook = load_workbook(path, read_only=True)
    try:
        yield workbook.active
    finally:
        workbook.close()


class TestResultWriter(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = pd.DataFrame({"房源编号": ["001", "002", "003"], "租金": [2500, 3500, 4500]})
        self.model = next(model["name"] for model in MODELS if model["api_key_env"] == "DEEPSEEK_API_KEY")

    def writer(self, data=None, **kwargs):
        return ResultWriter("北京", self.data if data is None else data,
                            results_dir=self.root, **kwargs)

    def test_paths(self):
        self.assertEqual(result_path("北京", results_dir=self.root),
                         self.root / "predictions/Beijing/0_shot.xlsx")
        self.assertEqual(result_path("Shanghai", 5, "random", results_dir=self.root),
                         self.root / "predictions/Shanghai/random/5_shot.xlsx")
        self.assertEqual(result_path("西安", 10, "similarity", "validation", self.root),
                         self.root / "validation/Xian/similarity/10_shot.xlsx")
        with self.assertRaises(ValueError):
            result_path("北京", 5)

    def test_flat_test_layout(self):
        self.assertEqual(result_path("北京", results_dir=self.root, test_layout=True),
                         self.root / "Beijing/0_shot.xlsx")
        self.assertEqual(result_path("北京", 5, "random", results_dir=self.root, test_layout=True),
                         self.root / "Beijing/random_5_shot.xlsx")
        self.assertEqual(result_path("北京", 5, "similarity", results_dir=self.root, test_layout=True),
                         self.root / "Beijing/similarity_5_shot.xlsx")
        writer = self.writer(test_layout=True)
        self.assertEqual(writer.path, self.root / "Beijing/0_shot.xlsx")
        writer.write_prediction("001", self.model, 2600)
        resumed = self.writer(test_layout=True)
        self.assertEqual(resumed.pending_ids(self.model), ["002", "003"])

    def test_prompts_and_existing_result_migration(self):
        prompts = {"001": "提示词一\n房源描述", "002": "提示词二", "003": "提示词三"}
        writer = self.writer(test_layout=True)
        writer.write_prediction("001", self.model, 2600)
        writer.workbook.close()
        migrated = self.writer(test_layout=True, prompts=prompts)
        self.assertEqual(migrated.pending_ids(self.model), ["002", "003"])
        self.assertEqual(migrated.headers[-1], "提示词")
        self.assertEqual(migrated.sheet.cell(2, len(migrated.headers)).value, prompts["001"])
        self.assertIsNotNone(migrated.sheet.cell(2, len(migrated.headers)).comment)
        migrated.workbook.close()
        resumed = self.writer(test_layout=True, prompts=prompts)
        self.assertEqual(resumed.pending_ids(self.model), ["002", "003"])
        resumed.workbook.close()
        with self.assertRaises(ValueError):
            self.writer(test_layout=True, prompts={**prompts, "001": "修改后的提示词"})

    def test_new_prompt_table(self):
        prompts = {"001": "提示词一", "002": "提示词二", "003": "提示词三"}
        writer = self.writer(test_layout=True, prompts=prompts)
        writer.write_prediction("003", self.model, 4500)
        with load_workbook_context(writer.path) as sheet:
            rows = list(sheet.values)
        self.assertEqual(rows[0][-1], "提示词")
        self.assertEqual([row[-1] for row in rows[1:]], list(prompts.values()))
        self.assertEqual(rows[3][rows[0].index(self.model)], 4500)
        writer.workbook.close()

    def test_write_and_resume(self):
        writer = self.writer()
        self.assertEqual(writer.pending_ids(self.model), ["001", "002", "003"])
        writer.write_prediction("003", self.model, 4600)
        writer.write_prediction("001", self.model, 2600)
        # 重新读取文件，即使输入数据顺序改变，也按房源 ID 对齐。
        resumed = self.writer(self.data.iloc[::-1])
        self.assertEqual(resumed.pending_ids(self.model), ["002"])
        self.assertFalse(resumed.write_prediction("001", self.model, 2600))
        with self.assertRaises(ValueError):
            resumed.write_prediction("001", self.model, 9999)
        with load_workbook_context(writer.path) as sheet:
            rows = list(sheet.values)
        col = rows[0].index(self.model)
        self.assertEqual(len(rows[0]), 2 + len(MODELS))
        self.assertEqual(rows[1][0], "001")
        self.assertEqual(rows[1][col], 2600)
        self.assertIsNone(rows[2][col])
        self.assertEqual(rows[3][col], 4600)
        self.assertTrue(all(rows[1][i] is None for i in range(2, len(rows[0])) if i != col))

    def test_batch_and_invalid_data(self):
        writer = self.writer()
        writer.write_prediction("002", self.model, 3300, save=False)
        self.assertIn("002", self.writer().pending_ids(self.model))
        writer.save()
        self.assertNotIn("002", self.writer().pending_ids(self.model))
        for value in (None, 0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                writer.write_prediction("001", self.model, value)
        with self.assertRaises(ValueError):
            writer.write_prediction("missing", self.model, 100)
        with self.assertRaises(ValueError):
            writer.write_prediction("001", "missing-model", 100)
        with self.assertRaises(ValueError):
            self.writer(self.data.assign(租金=[1, 2, 3]))
        with self.assertRaises(ValueError):
            self.writer(self.data.iloc[:2])

    def test_journal_survives_locked_excel_and_replays_once(self):
        writer = self.writer(journal=True)
        model = next(model for model in MODELS if model["name"] == self.model)
        writer.write_attempt("001", model, "config", status="成功", rent=2600)
        writer.write_attempt("002", model, "config", status="APIConnectionError")
        self.assertTrue(writer.journal_path.exists())
        with patch("_02_src._05_result_writer.os.replace", side_effect=PermissionError("locked")), \
             patch("_02_src._05_result_writer.time.sleep"):
            with self.assertRaises(PermissionError):
                writer.save()
        self.assertFalse(writer.path.exists())
        self.assertEqual(list(writer.path.parent.glob("*.xlsx")), [])
        self.assertEqual(list(writer.export_cache.iterdir()), [])
        writer.workbook.close()

        resumed = self.writer(journal=True)
        self.assertEqual(resumed.pending_ids(self.model), ["002", "003"])
        self.assertEqual(resumed.workbook["attempts"].max_row, 3)
        resumed.save()
        resumed.workbook.close()

        again = self.writer(journal=True)
        self.assertEqual(again.pending_ids(self.model), ["002", "003"])
        self.assertEqual(again.workbook["attempts"].max_row, 3)
        again.workbook.close()
        with self.assertRaises(ValueError):
            self.writer(self.data.assign(租金=[2501, 3500, 4500]), journal=True)

    def test_retry_save_only(self):
        writer = self.writer()
        import os
        real_replace = os.replace
        def fail_once(source, destination):
            if replace.call_count == 1:
                raise PermissionError("locked")
            real_replace(source, destination)

        with patch("_02_src._05_result_writer.os.replace", side_effect=fail_once) as replace, \
             patch("_02_src._05_result_writer.time.sleep") as sleep:
            writer.write_prediction("001", self.model, 2600)
            self.assertEqual(replace.call_count, 2)
            sleep.assert_called_once()
        self.assertNotIn("001", self.writer().pending_ids(self.model))

    def test_atomic_save_failure(self):
        writer = self.writer()
        with patch("_02_src._05_result_writer.os.replace", side_effect=PermissionError) as replace, \
             patch("_02_src._05_result_writer.time.sleep"):
            with self.assertRaises(PermissionError):
                writer.write_prediction("001", self.model, 2600)
            self.assertEqual(replace.call_count, 4)
        self.assertEqual(list(writer.path.parent.glob("*.xlsx")), [writer.path])
        recovery = list(writer.export_cache.glob("*.xlsx"))
        self.assertEqual(len(recovery), 1)
        with load_workbook_context(recovery[0]) as sheet:
            self.assertEqual(sheet.cell(2, writer.headers.index(self.model) + 1).value, 2600)
        self.assertIn("001", self.writer().pending_ids(self.model))
        writer.save()
        self.assertNotIn("001", self.writer().pending_ids(self.model))


if __name__ == "__main__":
    unittest.main(verbosity=2)
