"""从同城训练集选择 few-shot 参考房源。

保留参考样本 ID 和顺序供所有模型共用。
不得使用验证集或测试集的租金选择参考样本。
"""
import pandas as pd

from _01_config import RANDOM_SEED
from _02_src._01_data_loader import ID_COLUMN, TARGET_COLUMN


def select_random_examples(
    train_df: pd.DataFrame,
    k: int,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """从传入的同城训练集随机、不放回地抽取 k 条记录。

    返回有序字典列表，可直接传给 build_prompt 的 examples 参数。
    保留真实租金及房源编号；相同训练集、k 和 seed 可复现选择结果。
    调用方必须传入训练集（不要传验证集或测试集）。
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k 必须是非负整数")
    if k > len(train_df):
        raise ValueError(f"训练集只有 {len(train_df)} 条记录，无法抽取 {k} 条")
    if k == 0:
        return []

    for column in (ID_COLUMN, TARGET_COLUMN):
        if column not in train_df.columns:
            raise ValueError(f"训练集缺少字段：{column}")
    ids = train_df[ID_COLUMN]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("训练集房源编号存在缺失或重复")
    if train_df[TARGET_COLUMN].isna().any():
        raise ValueError("训练集存在缺失的真实租金")

    return train_df.sample(n=k, replace=False, random_state=seed).to_dict("records")
