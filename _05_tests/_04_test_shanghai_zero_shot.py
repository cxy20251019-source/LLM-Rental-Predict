"""通过 HTTPX 模拟传输测试上海入口，不连接真实服务。"""
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import httpx2 as httpx
except ModuleNotFoundError:
    import httpx
import pandas as pd
from openai import AsyncOpenAI
from openpyxl import load_workbook

from _01_config import FEATURE_COLUMNS, ROOT, MODEL_ALIASES
from _02_src._01_data_loader import ID_COLUMN, TARGET_COLUMN, split_data
from _02_src._03_prompt_builder import build_prompt
from _02_src._05_result_writer import ATTEMPT_HEADERS, result_path
from _03_experiments._01_run_zero_shot import result_lock, run_prepared_zero_shot


async def run_shanghai(model, data, prompts, **kwargs):
    # 旧上海测试改为覆盖通用执行器，而非保留第二套生产代码。
    kwargs.setdefault("concurrency", 1)
    return await run_prepared_zero_shot({"上海": (data, prompts)}, [MODEL_ALIASES[model]], **kwargs)


class TestShanghaiZeroShot(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = result_path("上海", results_dir=self.root)
        self.data = pd.read_csv(ROOT / "_01_data/test_data_50.csv", nrows=3)
        self.data[TARGET_COLUMN] = [123456789, 123456788, 123456787]
        features, _, ids = split_data(self.data, list(FEATURE_COLUMNS))
        self.ids = list(ids)
        self.prompts = {
            house_id: build_prompt("上海", row, language="zh")
            for house_id, (_, row) in zip(ids, features.iterrows())
        }
        self.requests = []
        self.content = " 3500\n"
        self.http_status = 200
        key_vars = {model["api_key_env"]: "mock-key" for model in MODEL_ALIASES.values()}
        self.enterContext(patch.dict(os.environ, key_vars, clear=True))
        self.enterContext(patch("_02_src._04_llm_client.load_dotenv"))
        self.enterContext(patch("_02_src._04_llm_client.AsyncOpenAI", side_effect=self.mock_client))

    def mock_client(self, **kwargs):
        return AsyncOpenAI(
            **kwargs,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(self.mock_response)),
        )

    def mock_response(self, request):
        body = json.loads(request.content)
        self.requests.append((request, body))
        if self.http_status != 200:
            return httpx.Response(self.http_status, json={"error": {"message": "test"}})
        event = {
            "id": f"mock-response-{len(self.requests)}", "created": 1,
            "object": "chat.completion.chunk", "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "delta": {"role": "assistant", "content": self.content}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 5, "total_tokens": 125},
        }
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode())

    async def run_model(self, model, limit=1):
        return await run_shanghai(model, self.data, self.prompts, limit=limit, results_dir=self.root)

    async def test_five_models_use_independent_requests_and_share_one_result_workbook(self):
        for key, model in MODEL_ALIASES.items():
            with self.subTest(model=key):
                self.assertTrue(await self.run_model(key))
                request, body = self.requests[-1]
                self.assertEqual(str(request.url), model["base_url"] + "/chat/completions")
                self.assertEqual(body, {
                    "model": model["model"],
                    "messages": [{"role": "user", "content": self.prompts[self.ids[0]]}],
                    "stream": True, "stream_options": {"include_usage": True},
                    **({"tool_choice": "none"} if key in ("openai", "deepseek") else {}),
                    **({"enable_search": False} if key == "qwen" else {}),
                })
                self.assertNotIn("123456789", body["messages"][0]["content"])
                self.assertNotIn(self.ids[0], body["messages"][0]["content"])
        self.assertEqual(len(self.requests), 5)
        workbook = load_workbook(self.path)
        self.addCleanup(workbook.close)
        self.assertEqual(
            tuple(cell.value for cell in workbook["predictions"][2])[2:7], (3500,) * 5,
        )
        row = tuple(cell.value for cell in workbook["attempts"][2])
        self.assertEqual(row[0], self.ids[0])
        self.assertEqual(row[9], 120)
        self.assertEqual(row[11], 5)
        self.assertEqual(json.loads(row[len(ATTEMPT_HEADERS)]), self.content)

    async def test_invalid_output_is_preserved_and_can_be_retried(self):
        self.assertTrue(await self.run_model("deepseek"))
        self.content = "=3500元\n"
        self.assertFalse(await self.run_model("deepseek"))
        self.content = "4300"
        self.assertTrue(await self.run_model("deepseek"))
        self.assertEqual([body["messages"][0]["content"] for _, body in self.requests],
                         [self.prompts[self.ids[i]] for i in (0, 1, 1)])
        workbook = load_workbook(self.path)
        self.addCleanup(workbook.close)
        failed = tuple(cell.value for cell in workbook["attempts"][3])
        self.assertEqual(failed[0], self.ids[1])
        self.assertIsNone(failed[4])
        self.assertEqual(json.loads(failed[len(ATTEMPT_HEADERS)]), "=3500元\n")
        self.assertEqual(workbook["predictions"]["E3"].value, 4300)

    async def test_output_threshold_saves_before_pausing_and_resume_skips_it(self):
        self.assertFalse(await run_shanghai(
            "glm", self.data, self.prompts, results_dir=self.root, pause_output_tokens=4,
        ))
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(await self.run_model("glm"))
        self.assertEqual([body["messages"][0]["content"] for _, body in self.requests],
                         [self.prompts[self.ids[0]], self.prompts[self.ids[1]]])
        workbook = load_workbook(self.path)
        self.addCleanup(workbook.close)
        self.assertEqual([row[0] for row in workbook["attempts"].iter_rows(min_row=2, values_only=True)],
                         self.ids[:2])

    async def test_parallel_pause_saves_in_flight_results_and_stops_new_requests(self):
        self.assertFalse(await run_shanghai(
            "glm", self.data, self.prompts, results_dir=self.root,
            concurrency=2, pause_output_tokens=4, max_retries=0,
        ))
        self.assertEqual(len(self.requests), 2)
        workbook = load_workbook(self.path)
        self.addCleanup(workbook.close)
        attempts = list(workbook["attempts"].iter_rows(min_row=2, values_only=True))
        self.assertCountEqual([(row[0], row[4]) for row in attempts],
                              [(house_id, 3500) for house_id in self.ids[:2]])

    async def test_auth_failure_stops_and_shared_workbook_is_locked(self):
        with result_lock(self.path):
            with self.assertRaisesRegex(ValueError, "另一个实验"):
                await self.run_model("openai")
        self.assertEqual(self.requests, [])
        self.http_status = 401
        self.assertFalse(await self.run_model("openai", limit=3))
        self.assertEqual(len(self.requests), 1)
        workbook = load_workbook(self.path)
        self.addCleanup(workbook.close)
        self.assertEqual(workbook["attempts"]["F2"].value, "HTTP 401")
        self.assertIsNone(workbook["predictions"]["C2"].value)
