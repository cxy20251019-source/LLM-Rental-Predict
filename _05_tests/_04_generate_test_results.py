"""虚构 Zero-shot 联调：复用与 Few-shot 完全相同的固定测试集。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _05_tests._07_generate_few_shot_test_results import generate_few_shot_test_results, main


async def generate_test_results(**kwargs):
    """预测全部 20 条固定虚构测试房源，不提供参考示例。"""
    return await generate_few_shot_test_results(shots=0, **kwargs)


if __name__ == "__main__":
    raise SystemExit(main(few_shot=False))
