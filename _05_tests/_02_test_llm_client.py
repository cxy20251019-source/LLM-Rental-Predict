"""离线测试 LLM 数值解析与独立请求，不连接真实 API。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

try:
    import httpx2 as httpx
except ModuleNotFoundError:
    import httpx

from openai import APIConnectionError, APIStatusError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _01_config import MODELS
from _02_src._04_llm_client import StreamInterruptedError, format_api_error, parse_rent, predict_rent, predict_rent_with_retry, request_completion


def chunk(content=None, finish=None, usage=None, reasoning=None, *, no_choices=False):
    return SimpleNamespace(
        id="mock-response", model="mock-returned-model", usage=usage,
        choices=[] if no_choices else [SimpleNamespace(
            index=0, finish_reason=finish,
            delta=SimpleNamespace(content=content, reasoning_content=reasoning),
        )],
    )


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True

    async def __aiter__(self):
        for item in self.chunks:
            if isinstance(item, Exception):
                raise item
            yield item


class TestLLMClient(unittest.IsolatedAsyncioTestCase):
    def test_parse_valid_rent(self):
        self.assertEqual(parse_rent(" 3500\n"), 3500.0)
        self.assertEqual(parse_rent("3500.5"), 3500.5)

    def test_parse_invalid_rent(self):
        for value in (None, "", "3500元", "约3500", "3500, 4000", "-1", "0", "NaN"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_rent(value)

    async def test_independent_request(self):
        create = AsyncMock(return_value=FakeStream([
            chunk(reasoning="不应混入正文的123"), chunk("35"), chunk("00", "stop"),
            chunk(usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5), no_choices=True),
        ]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        model = {"model": "mock-model", "request_options": {}}
        self.assertEqual(await predict_rent(client, model, "测试提示词"), 3500.0)
        create.assert_awaited_once_with(
            model="mock-model",
            messages=[{"role": "user", "content": "测试提示词"}],
            stream=True, stream_options={"include_usage": True},
        )

    async def test_all_configured_models(self):
        # 五种配置通过同一客户端函数；不访问网络。
        self.assertEqual(len(MODELS), 5)
        self.assertEqual(len({model["name"] for model in MODELS}), 5)
        for model in MODELS:
            with self.subTest(model=model["name"]):
                create = AsyncMock(return_value=FakeStream([
                    chunk(reasoning="内部推理文本"), chunk("3500", "stop"),
                ]))
                client = SimpleNamespace(chat=SimpleNamespace(
                    completions=SimpleNamespace(create=create)
                ))
                self.assertEqual(await predict_rent(client, model, "测试提示词"), 3500.0)
                create.assert_awaited_once_with(
                    model=model["model"],
                    messages=[{"role": "user", "content": "测试提示词"}],
                    **{**model["request_options"], "stream": True,
                       "stream_options": {"include_usage": True}},
                )

    async def test_fixed_offline_model_options(self):
        expected = {
            "OPENAI_API_KEY": {},
            "GLM_API_KEY": {},
            "DEEPSEEK_API_KEY": {"tool_choice": "none"},
            "QWEN_API_KEY": {"extra_body": {"enable_search": False}},
            "HUNYUAN_API_KEY": {},
        }
        self.assertEqual({m["api_key_env"]: m["request_options"] for m in MODELS}, expected)

    async def test_reject_search_before_request(self):
        for options in (
            {"tools": [{"type": "web_search"}]},
            {"tool_choice": "auto"},
            {"extra_body": {"enable_search": True}},
            {"extra_body": {"web_search_options": {"enable": True}}},
            {"extra_body": {"tool_choice": "required"}},
            {"web_search_options": {}},
        ):
            with self.subTest(options=options):
                create = AsyncMock()
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
                with self.assertRaises(ValueError):
                    await predict_rent(client, {"model": "mock", "request_options": options}, "test")
                create.assert_not_awaited()

    async def test_reject_explicit_server_search_evidence(self):
        for field, value in (
            ("search_results", [{"url": "https://example.invalid"}]),
            ("web_search", [{"title": "test"}]),
            ("tool_calls", [{"type": "function"}]),
            ("annotations", [{"type": "url_citation"}]),
            ("tool_usage", {"web_search_call": 1}),
        ):
            with self.subTest(field=field):
                response = chunk("3500", "stop")
                setattr(response, field, value)
                create = AsyncMock(return_value=FakeStream([response]))
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
                with self.assertRaises(ValueError):
                    await predict_rent(client, {"model": "mock"}, "test")

    def test_api_error_details_and_secret_redaction(self):
        request = httpx.Request("POST", "https://example.invalid")
        body = {"error": {"code": "invalid_parameter", "param": "tool_choice",
                          "message": "unsupported tool_choice; api_key=sk-testsecret123456"}}
        exc = APIStatusError("bad request", response=httpx.Response(400, request=request), body=body)
        result = format_api_error(exc, api_key="sk-testsecret123456")
        self.assertIn("HTTP 400", result)
        self.assertIn("param=tool_choice", result)
        self.assertIn("unsupported tool_choice", result)
        self.assertNotIn("sk-testsecret123456", result)
        auth = APIStatusError("auth", response=httpx.Response(401, request=request),
                              body={"error": {"message": "secret credential"}})
        self.assertEqual(format_api_error(auth), "HTTP 401")

    async def test_retry_connection_error(self):
        error = APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
        with patch("_02_src._04_llm_client.predict_rent", new_callable=AsyncMock) as call, \
             patch("_02_src._04_llm_client.asyncio.sleep", new_callable=AsyncMock) as sleep:
            call.side_effect = [error, error, 3500.0]
            self.assertEqual(await predict_rent_with_retry(None, {}, "test"), 3500.0)
            self.assertEqual(call.await_count, 3)
            self.assertEqual([args.args[0] for args in sleep.await_args_list], [2.0, 4.0])

    async def test_retry_exhausted(self):
        error = APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
        with patch("_02_src._04_llm_client.predict_rent", new_callable=AsyncMock) as call, \
             patch("_02_src._04_llm_client.asyncio.sleep", new_callable=AsyncMock) as sleep:
            call.side_effect = error
            with self.assertRaises(APIConnectionError):
                await predict_rent_with_retry(None, {}, "test", max_retries=3)
            self.assertEqual(call.await_count, 4)
            self.assertEqual([args.args[0] for args in sleep.await_args_list], [2.0, 4.0, 8.0])

    async def test_no_retry_auth_or_invalid_output(self):
        request = httpx.Request("POST", "https://example.invalid")
        error = APIStatusError("unauthorized", response=httpx.Response(401, request=request), body=None)
        for failure in (error, ValueError("输出不是数字")):
            with patch("_02_src._04_llm_client.predict_rent", new_callable=AsyncMock) as call, \
                 patch("_02_src._04_llm_client.asyncio.sleep", new_callable=AsyncMock) as sleep:
                call.side_effect = failure
                with self.assertRaises(type(failure)):
                    await predict_rent_with_retry(None, {}, "test")
                self.assertEqual(call.await_count, 1)
                sleep.assert_not_awaited()

    async def test_truncated_response(self):
        create = AsyncMock(return_value=FakeStream([chunk("35", "length")]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with self.assertRaises(ValueError):
            await predict_rent(client, {"model": "mock-model"}, "测试提示词")


    async def test_stream_usage_and_metadata(self):
        usage = SimpleNamespace(prompt_tokens=18, completion_tokens=20)
        stream = FakeStream([chunk("3500", "stop"), chunk(usage=usage, no_choices=True)])
        create = AsyncMock(return_value=stream)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        result = await request_completion(client, {"model": "mock"}, "test")
        self.assertEqual(result.id, "mock-response")
        self.assertEqual(result.model, "mock-returned-model")
        self.assertIs(result.usage, usage)
        self.assertTrue(stream.closed)

    async def test_stream_missing_finish_retries_without_partial_value(self):
        partial = FakeStream([chunk("35")])
        full = FakeStream([chunk("4800", "stop")])
        create = AsyncMock(side_effect=[partial, full])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch("_02_src._04_llm_client.asyncio.sleep", new_callable=AsyncMock):
            self.assertEqual(await predict_rent_with_retry(client, {"model": "mock"}, "test"), 4800)
        self.assertEqual(create.await_count, 2)
        self.assertTrue(partial.closed and full.closed)

    async def test_stream_read_timeout_retries(self):
        partial = FakeStream([chunk("35"), httpx.ReadTimeout("timeout")])
        full = FakeStream([chunk("4800", "stop")])
        create = AsyncMock(side_effect=[partial, full])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch("_02_src._04_llm_client.asyncio.sleep", new_callable=AsyncMock):
            self.assertEqual(await predict_rent_with_retry(client, {"model": "mock"}, "test"), 4800)
        self.assertEqual(create.await_count, 2)

    async def test_stream_tail_timeout_after_stop_does_not_retry(self):
        stream = FakeStream([chunk("3500", "stop"), httpx.ReadTimeout("timeout")])
        create = AsyncMock(return_value=stream)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        result = await predict_rent_with_retry(client, {"model": "mock"}, "test", return_completion=True)
        self.assertEqual(result.choices[0].message.content, "3500")
        self.assertIsNone(result.usage)
        self.assertEqual(create.await_count, 1)


if __name__ == "__main__":
    unittest.main()
