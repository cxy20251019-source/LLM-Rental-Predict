"""数据准备与正式实验入口；Zero-shot 和 Few-shot 共用参数解析。"""

import argparse
import asyncio
import shlex
import sys

from _01_config import CITIES, CONCURRENCY, DATA_PATH, MAX_MODEL_CONCURRENCY, MAX_RETRIES, MODEL_ALIASES, SHOTS
from _02_src._01_data_loader import fix_data
from _03_experiments._01_run_zero_shot import run_zero_shot
from _03_experiments._02_run_few_shot import run_few_shot_experiment


def _parse_run_arguments(parser, run_parser, argv, *, interactive):
    if interactive:
        run_parser.print_help()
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
            if args.command in ("zero-shot", "few-shot"):
                active = getattr(args, "_run_parser", run_parser)
                if not (args.dry_run or args.models or args.all_models):
                    active.error("正式预测请用 --models 选择模型，或用 --all-models 全选")
                if any(v is not None and v <= 0 for v in (args.pause_output_tokens, args.timeout_seconds)):
                    active.error("Token 阈值和超时必须为正数")
        except SystemExit:
            if not interactive:
                raise
        else:
            return args


def add_prediction_arguments(parser, *, few_shot=False, direct=False, synthetic=False):
    """共用原 Zero-shot 参数；Few-shot 只新增 --shots。"""
    command = "few-shot" if few_shot else "zero-shot"
    parser.set_defaults(command=command, _run_parser=parser)
    model_list = "\n".join(f"  {alias:<9} {model['name']}" for alias, model in MODEL_ALIASES.items())
    prefix = "" if direct else command + " "
    shot = " --shots 5" if few_shot else ""
    examples = (
        ("--models qwen --city 北京", "用千问预测北京测试集"),
        ("--models qwen hunyuan --city 上海 西安", "用千问和混元预测上海、西安"),
        ("--models qwen --city 北京 --dry-run", "本地预检北京测试集和千问"),
        ("--all-models --city 北京", "用全部模型预测北京测试集"),
    )
    if synthetic:
        examples = tuple(item for item in examples if "上海" not in item[0])
    example_list = "\n".join(f"  {prefix + flags + shot:<64} {description}" for flags, description in examples)
    example_title = "Run 栏参数示例" if direct else "PyCharm 运行参数示例"
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = (
        f"模型简称与实际模型\n{model_list}\n\n"
        f"{example_title}\n{example_list}\n\n"
        + ("虚构联调仅使用北京标签的 20 条固定测试房源。" if synthetic else "城市用空格分隔，默认北京、上海和西安。")
        + "默认预测整个测试集，续跑只补齐所选模型的空白结果。"
        + ("省略 --shots 时依次运行所有非零 shot。" if few_shot else "")
    )
    parser.add_argument("--city", dest="cities", nargs="+",
                        choices=("北京",) if synthetic else CITIES,
                        help="选择城市，虚构联调仅支持北京" if synthetic else "选择城市，多项用空格分隔，默认三城")
    parser.add_argument("--dry-run", action="store_true", help="本地预检所选城市、模型和提示词")
    if not synthetic:
        parser.add_argument("--limit", type=int, choices=range(1, 6), metavar="1-5",
                            help="可选调试参数：每个城市、模型最多处理 N 条待预测房源；默认全部")
    parser.add_argument("--concurrency", type=int, choices=range(1, MAX_MODEL_CONCURRENCY + 1),
                        default=5 if synthetic else CONCURRENCY,
                        help="每模型初始滚动并发额度；退出后动态分配")
    parser.add_argument("--max-retries", type=int, choices=range(MAX_RETRIES + 1), default=MAX_RETRIES)
    parser.add_argument("--pause-output-tokens", type=int, help="输出超阈值后停止派发，保存已在途请求并暂停该模型")
    parser.add_argument("--timeout-seconds", type=int, help="单次请求超时秒数")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--models", nargs="+", choices=MODEL_ALIASES, help="填写模型简称，多项用空格分隔")
    selection.add_argument("--all-models", action="store_true", help="调用全部配置的模型")
    if few_shot:
        parser.add_argument("--shots", type=int, choices=SHOTS[1:], default=None, help="参考示例数量；省略时依次运行 1、5、10、20-shot")


def main(argv: list[str] | None = None, *, zero_shot_only=False, few_shot_only=False) -> int:
    if zero_shot_only and few_shot_only:
        raise ValueError("不能同时指定两种独立入口")
    direct = zero_shot_only or few_shot_only
    parser = argparse.ArgumentParser(description="三城房屋月租金预测实验")
    if direct:
        run_parser = parser
        add_prediction_arguments(run_parser, few_shot=few_shot_only, direct=True)
    else:
        commands = parser.add_subparsers(dest="command")
        commands.add_parser("prepare-data", help="生成楼层规范后的 Excel")
        run_parser = commands.add_parser("zero-shot", help="对所选城市的测试集运行 zero-shot 预测")
        add_prediction_arguments(run_parser)
        few = commands.add_parser("few-shot", help="对所选城市的测试集运行 random few-shot 预测")
        add_prediction_arguments(few, few_shot=True)

    args = _parse_run_arguments(parser, run_parser, argv, interactive=direct and argv == [])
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

    model_names = [MODEL_ALIASES[alias]["name"] for alias in args.models] if args.models else None
    kwargs = dict(model_names=model_names, cities=args.cities, dry_run=args.dry_run,
                  limit=args.limit, concurrency=args.concurrency, max_retries=args.max_retries,
                  pause_output_tokens=args.pause_output_tokens, timeout_seconds=args.timeout_seconds)
    try:
        if args.command == "few-shot":
            completed = asyncio.run(run_few_shot_experiment(shots=args.shots, **kwargs))
        else:
            completed = asyncio.run(run_zero_shot(**kwargs))
        return 0 if completed else 1
    except (KeyError, OSError, ValueError) as exc:
        print(f"实验停止：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
