"""上海 Zero-shot 实验入口。"""
import argparse
import asyncio
import sys

from _01_config import CONCURRENCY, MAX_RETRIES, SHANGHAI_MODELS
from _03_experiments._01_run_zero_shot import prepare_shanghai, run_shanghai


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SHANGHAI_MODELS, help="选择一个模型")
    parser.add_argument("--pause-output-tokens", type=int,
                        help="单条输出超过此值时，在保存后暂停；不限制 API 生成")
    parser.add_argument("--timeout-seconds", type=int, help="每次 API 请求的客户端等待时间（秒）")
    parser.add_argument("--concurrency", type=int, choices=range(1, CONCURRENCY + 1), default=1,
                        help="同时处理的房源数，默认 1")
    parser.add_argument("--max-retries", type=int, choices=range(MAX_RETRIES + 1), default=MAX_RETRIES,
                        help="单条请求遇到临时错误时的额外尝试次数；0 表示禁用自动重试")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="离线检查数据和全部 400 条提示词")
    mode.add_argument("--limit", type=int, choices=range(1, 6), help="联调最多 1–5 条待预测房源")
    mode.add_argument("--full", action="store_true", help="经确认后预测全部剩余房源，可能产生费用")
    args = parser.parse_args()
    if args.pause_output_tokens is not None and args.pause_output_tokens <= 0:
        parser.error("--pause-output-tokens 必须是正整数")
    if args.timeout_seconds is not None and args.timeout_seconds <= 0:
        parser.error("--timeout-seconds 必须是正整数")
    if not args.check and args.model is None:
        parser.error("--limit 和 --full 均须指定 --model")
    try:
        data, prompts = prepare_shanghai()
        if args.check:
            print("上海：训练 1200、验证 400、测试 400 条。编号无重复或跨集重叠。")
            print(f"离线检查通过：已构建 {len(prompts)} 条 Zero-shot 提示词。")
            return 0
        return 0 if asyncio.run(run_shanghai(
            args.model, data, prompts, limit=args.limit, pause_output_tokens=args.pause_output_tokens,
            timeout_seconds=args.timeout_seconds,
            concurrency=args.concurrency, max_retries=args.max_retries,
        )) else 1
    except (KeyError, OSError, ValueError) as exc:
        print(f"实验停止：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
