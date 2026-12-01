"""离线预览同一测试房源的不同 shot 提示词，不调用 API。"""
import argparse
import sys
from pathlib import Path

# 支持直接在 PyCharm 中运行当前文件。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _01_config import CITIES, DATA_PATH, PROMPT_LANGUAGE, RANDOM_SEED, SHOTS
from _02_src._01_data_loader import ID_COLUMN, load_data
from _02_src._02_selection import select_random_examples
from _02_src._03_prompt_builder import build_prompt, format_property


def preview_few_shot_prompts(
    city: str = "上海",
    shots: tuple[int, ...] = SHOTS,
    language: str = PROMPT_LANGUAGE,
    seed: int = RANDOM_SEED,
) -> dict[int, str]:
    """生成并打印不同 shot 的完整 Prompt，同时返回 {shot: prompt}。"""
    if not DATA_PATH.is_file():
        raise FileNotFoundError("请先在项目根目录运行 python _03_main.py prepare-data")
    if not shots or any(isinstance(k, bool) or not isinstance(k, int) or k < 0 for k in shots):
        raise ValueError("shots 必须包含至少一个非负整数")

    train_df = load_data(city, "train")
    test_df = load_data(city, "test")
    if test_df.empty:
        raise ValueError("测试集为空")
    if set(train_df[ID_COLUMN]) & set(test_df[ID_COLUMN]):
        raise ValueError("训练集与测试集存在重复房源编号")

    # 固定同一条待预测房源；仅从训练集中抽取带标签的示例。
    target = test_df.sample(n=1, random_state=seed).iloc[0]
    # 一次抽取最大 shot，其余取前 K 条，方便控制示例顺序与比较。
    pool = select_random_examples(train_df, max(shots), seed=seed)

    prompts = {}
    for k in shots:
        examples = pool[:k]
        prompt = build_prompt(city, target, examples=examples, language=language)

        # 检查示例数量和待预测段，确保真实测试租金未被加入。
        rent_label = "真实月租金：" if language == "zh" else "True monthly rent:"
        target_label = "待预测房源：" if language == "zh" else "Property to predict: "
        if prompt.count(rent_label) != k:
            raise AssertionError(f"{k}-shot 示例标签数量不正确")
        if prompt.split("\n\n")[-1] != target_label + format_property(target, language):
            raise AssertionError("待预测房源段与无租金模板不一致")

        prompts[k] = prompt
        print(f"\n{'=' * 70}")
        print(f"{city} | {k}-shot | 测试房源编号：{target[ID_COLUMN]}")
        print(f"示例房源编号：{', '.join(str(row[ID_COLUMN]) for row in examples) or '无'}")
        print("=" * 70)
        print(prompt)

    return prompts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线预览不同 shot 的租金预测提示词")
    parser.add_argument("--city", choices=CITIES, default="上海")
    parser.add_argument("--shots", nargs="+", type=int, default=SHOTS)
    parser.add_argument("--language", choices=("zh", "en"), default=PROMPT_LANGUAGE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    preview_few_shot_prompts(args.city, tuple(args.shots), args.language, args.seed)
