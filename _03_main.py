"""数据准备与正式实验入口。"""

import argparse
import asyncio
import shlex
import sys

from _01_config import CITIES, CONCURRENCY, DATA_PATH, MAX_MODEL_CONCURRENCY, MAX_RETRIES, MODEL_ALIASES
from _02_src._01_data_loader import fix_data
from _03_experiments._01_run_zero_shot import run_zero_shot


def _parse_run_arguments(parser, zero_shot, argv, *, interactive):
    if interactive:
        zero_shot.print_help()
        print("\n在下方输入一整行参数并按回车。直接按回车退出。", flush=True)

    while True:
        if interactive:
            try:
                line = input("运行参数 > ").strip()
            except (EOFError, KeyboardInterrupt):
                line = ""
            if not line:
                print("\n已结束参数输入。", flush=True)
                return None
            try:
                argv = shlex.split(line)
            except ValueError:
                print("参数中的引号未闭合，请重新输入。", flush=True)
                continue

        try:
            args = parser.parse_args(argv)
            if args.command == "zero-shot":
                if not (args.dry_run or args.models or args.all_models):
                    zero_shot.error("正式预测请用 --models 选择模型，或用 --all-models 全选")
                if any(v is not None and v <= 0 for v in (args.pause_output_tokens, args.timeout_seconds)):
                    zero_shot.error("Token 阈值和超时必须为正数")
        except SystemExit:
            if not interactive:
                raise
        else:
            return args


def main(argv: list[str] | None = None, *, zero_shot_only: bool = False) -> int:
    parser = argparse.ArgumentParser(description="三城房屋月租金预测实验")
    if zero_shot_only:
        zero_shot = parser
        zero_shot.set_defaults(command="zero-shot")
    else:
        commands = parser.add_subparsers(dest="command")
        commands.add_parser("prepare-data", help="生成楼层规范后的 Excel")
        zero_shot = commands.add_parser("zero-shot", help="对所选城市的测试集运行 zero-shot 预测")
    model_names_by_alias = {alias: model["name"] for alias, model in MODEL_ALIASES.items()}
    prefix = "" if zero_shot_only else "zero-shot "
    model_list = "\n".join(f"  {alias:<9} {name}" for alias, name in model_names_by_alias.items())
    examples = (
        ("--models qwen --city 北京", "用千问预测北京测试集"),
        ("--models qwen hunyuan --city 上海 西安", "用千问和混元预测上海、西安"),
        ("--models qwen --city 北京 --dry-run", "本地预检北京测试集和千问"),
        ("--all-models --city 北京", "用全部模型预测北京测试集"),
    )
    example_list = "\n".join(f"  {prefix + flags:<52} {description}" for flags, description in examples)
    example_title = "Run 栏参数示例" if zero_shot_only else "PyCharm 运行参数示例"
    zero_shot.formatter_class = argparse.RawDescriptionHelpFormatter
    zero_shot.epilog = (
        f"模型简称与实际模型\n{model_list}\n\n"
        f"{example_title}\n{example_list}\n\n"
        "城市用空格分隔，默认北京、上海和西安。"
        "正式预测读取所选城市的测试集，续跑只补齐所选模型的空白结果。"
    )
    zero_shot.add_argument("--city", dest="cities", nargs="+", choices=CITIES, help="选择城市，多项用空格分隔，默认三城")
    zero_shot.add_argument("--dry-run", action="store_true", help="本地预检所选城市、模型和提示词")
    zero_shot.add_argument("--limit", type=int, choices=range(1, 6), metavar="1-5", help="每个城市、模型最多处理 N 条待预测房源")
    zero_shot.add_argument("--concurrency", type=int, choices=range(1, MAX_MODEL_CONCURRENCY + 1), default=CONCURRENCY,
                           help=f"每模型初始滚动并发额度（默认 {CONCURRENCY}）；动态分配，单模型最多 {MAX_MODEL_CONCURRENCY}")
    zero_shot.add_argument("--max-retries", type=int, choices=range(MAX_RETRIES + 1), default=MAX_RETRIES)
    zero_shot.add_argument("--pause-output-tokens", type=int, help="输出超阈值后停止派发，保存已在途请求并暂停该模型")
    zero_shot.add_argument("--timeout-seconds", type=int, help="单次请求超时秒数")
    selection = zero_shot.add_mutually_exclusive_group()
    selection.add_argument("--models", nargs="+", choices=model_names_by_alias, help="填写要调用的模型简称，多项用空格分隔")
    selection.add_argument("--all-models", action="store_true", help="调用全部配置的模型")
    args = _parse_run_arguments(parser, zero_shot, argv, interactive=zero_shot_only and argv == [])
    if args is None:
        return 0
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "prepare-data":
        changes = fix_data()
        for sheet, count in changes.items():
            print(f"{sheet} 规范 {count} 条")
        print(f"已生成 {DATA_PATH}，合计规范 {sum(changes.values())} 条")
        return 0

    model_names = [model_names_by_alias[alias] for alias in args.models] if args.models else None
    try:
        completed = asyncio.run(run_zero_shot(
            model_names=model_names, cities=args.cities, dry_run=args.dry_run,
            limit=args.limit, concurrency=args.concurrency, max_retries=args.max_retries,
            pause_output_tokens=args.pause_output_tokens, timeout_seconds=args.timeout_seconds,
        ))
        return 0 if completed else 1
    except (KeyError, OSError, ValueError) as exc:
        print(f"实验停止：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
