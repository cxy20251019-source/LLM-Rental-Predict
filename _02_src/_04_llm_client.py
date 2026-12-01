"""统一调用 OpenAI-compatible LLM 接口，并解析月租金。"""
import asyncio
import math
import os
import re
from types import SimpleNamespace

try:
    import httpx2 as httpx
except ModuleNotFoundError:
    import httpx

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from _01_config import ROOT, LLM_TIMEOUT, MAX_RETRIES, RETRY_BASE_DELAY


def create_client(model_config: dict, *, timeout_seconds=None) -> AsyncOpenAI:
    """读取本地密钥，为指定模型创建可复用的异步客户端。"""
    load_dotenv(ROOT / ".env")
    api_key = os.getenv(model_config["api_key_env"], "").strip()
    base_url = os.getenv(model_config["base_url_env"], "").strip() or model_config.get("base_url")
    if not api_key:
        raise ValueError(f"请在本地 .env 或环境变量中配置 {model_config['api_key_env']}")
    if not base_url:
        raise ValueError(f"请配置 {model_config['base_url_env']}")

    # 禁用 SDK 自动重试，由 predict_rent_with_retry 统一控制重试次数。
    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=LLM_TIMEOUT if timeout_seconds is None else timeout_seconds,
        max_retries=0,
    )


def parse_rent(response: str | None) -> float:
    """只接受正的普通数值，不将单位、解释或失败响应当作预测值。"""
    if response is None:
        raise ValueError("模型未返回文本")
    value = response.strip()
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
        raise ValueError("模型输出不符合纯数字格式")
    rent = float(value)
    if not math.isfinite(rent) or rent <= 0:
        raise ValueError("预测租金必须是有限正数")
    return rent


class StreamInterruptedError(RuntimeError):
    """流式响应在收到结束状态前中断，可以重试。"""


def format_api_error(exc: APIStatusError, *, api_key=None, prompt=None):
    """保留可诊断的错误摘要，避免记录完整请求、响应体、认证密钥。"""
    status = f"HTTP {exc.status_code}"
    body = exc.body
    error = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(error, dict):
        return status
    fields = []
    for name in ("code", "param", "message"):
        value = error.get(name)
        if not isinstance(value, (str, int)):
            continue
        # 认证/权限错误可能回显完整或部分密钥，不保存其 message。
        if name == "message" and exc.status_code in (401, 403):
            continue
        value = str(value)
        for secret in (api_key, prompt):
            if isinstance(secret, str) and secret:
                value = value.replace(secret, "[已隐藏]")
        value = re.sub(r"(?i)\bBearer\s+[^\s,;]+", "Bearer [已隐藏]", value)
        value = re.sub(r"(?i)\bsk-[A-Za-z0-9_-]{8,}", "[已隐藏]", value)
        value = re.sub(r"(?i)(api[_ -]?key|token|authorization)\s*[:=]\s*['\"]?[^\s,'\";]+",
                       r"\1=[已隐藏]", value)
        value = " ".join(value.split())[:500]
        if value:
            fields.append(f"{name}={value}")
    return status + (": " + "; ".join(fields) if fields else "")


def validate_offline_options(options):
    """拒绝声明工具或搜索选项，含 SDK extra_body；不静默改写不合规请求。"""
    for body in (options, options.get("extra_body") or {}):
        if not isinstance(body, dict):
            raise ValueError("请求参数必须为字典")
        if body.get("tools") or body.get("functions") or body.get("tool_choice", "none") != "none":
            raise ValueError("非联网实验禁止工具调用")
        if body.get("function_call", "none") != "none":
            raise ValueError("非联网实验禁止函数调用")
        if "enable_search" in body and body["enable_search"] is not False:
            raise ValueError("非联网实验禁止开启搜索")
        if any(key in body for key in ("web_search_options", "search_options", "web_search", "search_enable")):
            raise ValueError("非联网实验禁止传入联网搜索配置")


def _field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _reject_tool_evidence(obj):
    """拒绝服务端明确返回的工具/搜索证据；无证据不代表已验证服务端完全离线。"""
    if any(_field(obj, key) for key in ("tool_calls", "function_call", "search_results", "web_search")):
        raise ValueError("非联网实验收到工具或搜索调用记录")
    for annotation in _field(obj, "annotations") or ():
        if _field(annotation, "type") == "url_citation":
            raise ValueError("非联网实验收到网页引用")
    tool_usage = _field(obj, "tool_usage")
    if _field(tool_usage, "web_search_call"):
        raise ValueError("非联网实验收到搜索用量")


async def request_completion(client: AsyncOpenAI, model_config: dict, prompt: str):
    """独立流式请求；拼接正文并保留结束状态、响应 ID 和最终用量。"""
    options = dict(model_config.get("request_options", {}))
    validate_offline_options(options)
    options["stream"] = True
    options["stream_options"] = {
        **(options.get("stream_options") or {}),
        "include_usage": True,
    }
    stream = await client.chat.completions.create(
        model=model_config["model"],
        messages=[{"role": "user", "content": prompt}],
        **options,
    )
    parts = []
    finish_reason = None
    response_id = None
    returned_model = None
    usage = None
    try:
        async with stream:
            async for chunk in stream:
                _reject_tool_evidence(chunk)
                response_id = getattr(chunk, "id", None) or response_id
                returned_model = getattr(chunk, "model", None) or returned_model
                if getattr(chunk, "usage", None) is not None:
                    usage = chunk.usage
                    _reject_tool_evidence(usage)
                # 最终用量块可不含 choices；不把 reasoning_content 混入正文。
                for choice in (getattr(chunk, "choices", None) or []):
                    if getattr(choice, "index", 0) != 0:
                        continue
                    delta = getattr(choice, "delta", None)
                    _reject_tool_evidence(choice)
                    _reject_tool_evidence(delta)
                    content = getattr(delta, "content", None)
                    if content is not None:
                        parts.append(content)
                    if getattr(choice, "finish_reason", None) is not None:
                        finish_reason = choice.finish_reason
    except (httpx.TransportError, APIConnectionError) as exc:
        # SDK 创建请求时会转换连接异常，但流迭代期间可能直接抛出 HTTPX 异常。
        if finish_reason != "stop":
            raise StreamInterruptedError(f"流式响应中断：{type(exc).__name__}") from exc
        # 已收到明确的正常结束状态，仅末尾用量块可能丢失。
        # 不重复调用已完成的请求，也不伪造 Token 数。
        print(f"流式正文已结束，但尾部连接中断：{type(exc).__name__}", flush=True)
    if finish_reason is None:
        raise StreamInterruptedError("流结束但未收到 finish_reason，拒绝使用部分预测值")
    if usage is None:
        print(f"{model_config['model']} 流式响应未返回 Token 用量，相关字段留空", flush=True)
    return SimpleNamespace(
        id=response_id,
        model=returned_model,
        usage=usage,
        choices=[SimpleNamespace(
            finish_reason=finish_reason,
            message=SimpleNamespace(content="".join(parts)),
        )],
    )


def parse_completion(response) -> float:
    if not response.choices:
        raise ValueError("模型未返回候选结果")
    choice = response.choices[0]
    if choice.finish_reason != "stop":
        raise ValueError("模型输出未完整生成")
    return parse_rent(choice.message.content)


async def predict_rent(client: AsyncOpenAI, model_config: dict, prompt: str) -> float:
    return parse_completion(await request_completion(client, model_config, prompt))


async def predict_rent_with_retry(
    client: AsyncOpenAI, model_config: dict, prompt: str,
    *, max_retries: int = MAX_RETRIES, return_completion: bool = False,
):
    """对临时网络/API错误重试；输出格式错误及永久性错误直接抛出。"""
    if max_retries < 0:
        raise ValueError("重试次数不能为负数")
    call = request_completion if return_completion else predict_rent
    for attempt in range(max_retries + 1):
        try:
            return await call(client, model_config, prompt)
        except (APIConnectionError, APIStatusError, StreamInterruptedError) as exc:
            retryable = isinstance(exc, (APIConnectionError, StreamInterruptedError)) or (
                isinstance(exc, APIStatusError)
                and (exc.status_code in (408, 429) or 500 <= exc.status_code < 600)
            )
            if not retryable or attempt == max_retries:
                raise
            delay = RETRY_BASE_DELAY * 2 ** attempt
            # 尊重服务器明确给出的重试间隔（秒）；忽略无效或非数字值。
            if isinstance(exc, APIStatusError):
                try:
                    retry_after = float(exc.response.headers.get("retry-after", "0"))
                    if math.isfinite(retry_after):
                        delay = max(delay, retry_after)
                except (TypeError, ValueError):
                    pass
            reason = f"HTTP {exc.status_code}" if isinstance(exc, APIStatusError) else type(exc).__name__
            print(f"API {reason}，{delay:g} 秒后重试（{attempt + 1}/{max_retries}）", flush=True)
            await asyncio.sleep(delay)
