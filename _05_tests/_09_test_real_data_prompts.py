"""真实三城全量 Prompt 回归检查；不请求模型，也不写入正式结果目录。"""
import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _01_config import CITIES, FEATURE_COLUMNS, RANDOM_SEED, SHOTS
from _02_src._01_data_loader import SOURCE_PATH, ID_COLUMN, fix_data, load_city_data
from _02_src._02_selection import select_random_examples
from _02_src._03_prompt_builder import FACILITIES, OTHER_TAGS, format_property
from _03_experiments._01_run_zero_shot import prepare_city
from _03_experiments._02_run_few_shot import prepare_few_shot


class TestRealDataPrompts(unittest.TestCase):
    def test_full_dataset(self):
        excluded = {
            "租金": 987654321, "押金_元": 987654321, "服务费_元": 987654321,
            "中介费_元": 987654321, "付款方式": "EXCLUDED_MARKER",
            "车位": "EXCLUDED_MARKER", "维护时间": "EXCLUDED_MARKER",
            "页面网址": "EXCLUDED_MARKER", "房源编号": "EXCLUDED_MARKER",
        }
        totals = dict.fromkeys(SHOTS, 0)
        properties = 0
        with TemporaryDirectory() as temp, patch(
            "_03_experiments._01_run_zero_shot.create_client",
            side_effect=AssertionError("offline test must not call API"),
        ):
            data_path = Path(temp) / "normalized.xlsx"
            fix_data(SOURCE_PATH, data_path)
            for city in CITIES:
                train, validation, test = load_city_data(city, data_path)
                seen = set()
                lookup = {}
                for frame, expected in zip((train, validation, test), (1200, 400, 400), strict=True):
                    self.assertEqual(len(frame), expected)
                    self.assertTrue(frame[ID_COLUMN].is_unique)
                    self.assertFalse(seen & set(frame[ID_COLUMN]))
                    seen.update(frame[ID_COLUMN])
                    self.assertTrue(set(FEATURE_COLUMNS) <= set(frame.columns))
                    for row in frame.to_dict("records"):
                        zh = format_property(row, "zh")
                        en = format_property(row, "en")
                        self.assertTrue(en)
                        self.assertIn(
                            f"WGS84经度：{float(row['wgs84_lng']):.6f}，纬度：{float(row['wgs84_lat']):.6f}", zh)
                        for field, label in (("区县级", "行政区"), ("电梯", "电梯"),
                                             ("燃气", "燃气"), ("看房", "看房")):
                            self.assertIn(f"{label}：{row[field]}", zh)
                        self.assertEqual(zh, format_property({**row, **excluded}, "zh"))
                        self.assertNotIn("押一付一", zh)
                        for raw, mapping in (("标签", OTHER_TAGS), ("配套设置", FACILITIES)):
                            for tag in set(str(row[raw]).split(",")) & mapping.keys():
                                self.assertIn(tag, zh)
                        if frame is train:
                            lookup[row[ID_COLUMN]] = zh + f" 真实月租金：{row['租金']}元。"
                        properties += 1
                _, zero = prepare_city(city, data_path)
                self.assertEqual(len(zero), 400)
                totals[0] += len(zero)
                for row in test.to_dict("records"):
                    self.assertEqual(zero[row[ID_COLUMN]].split("\n\n")[-1],
                                     "待预测房源：" + format_property(row))
                for shots in SHOTS[1:]:
                    _, prompts = prepare_few_shot(city, train, test, shots=shots)
                    self.assertEqual(len(prompts), 400)
                    self.assertEqual(prompts, prepare_few_shot(city, train, test, shots=shots)[1])
                    for row in test.to_dict("records"):
                        house_id = row[ID_COLUMN]
                        prompt = prompts[house_id]
                        parts = prompt.split("\n\n")
                        baseline = zero[house_id].split("\n\n")
                        self.assertEqual(len(parts), shots + 2)
                        self.assertEqual((parts[0], parts[-1]), (baseline[0], baseline[-1]))
                        key = f"{RANDOM_SEED}:{city}:{house_id}".encode("utf-8")
                        seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
                        examples = select_random_examples(train, shots, seed=seed)
                        self.assertEqual(len({x[ID_COLUMN] for x in examples}), shots)
                        self.assertEqual([p.split("：", 1)[1] for p in parts[1:-1]],
                                         [lookup[x[ID_COLUMN]] for x in examples])
                        self.assertEqual(prompt.count("真实月租金："), shots)
                        self.assertNotIn("真实月租金：", parts[-1])
                        self.assertLessEqual(len(prompt), 32767)
                    totals[shots] += len(prompts)
        self.assertEqual(properties, 6000)
        self.assertEqual(totals, dict.fromkeys(SHOTS, 1200))
        print(f"真实房源 {properties} 条；正式中文 Prompt {sum(totals.values())} 条；全部通过。")


if __name__ == "__main__":
    unittest.main()
