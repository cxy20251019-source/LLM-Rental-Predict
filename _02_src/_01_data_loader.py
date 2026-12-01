"""三城 Excel 数据的楼层规范、工作表读取和特征提取。"""
import re
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from _01_config import CITIES, CITY_DIRS, DATA_PATH, ROOT, SPLITS

SOURCE_PATH = ROOT / "_01_data" / "三城数据_随机划分.xlsx"
FLOOR_CODES = {"地下室": 0, "低楼层": 1, "中楼层": 2, "高楼层": 3}
ID_COLUMN = "房源编号"
TARGET_COLUMN = "租金"


def normalize_floor(value: str) -> str:
    """统一为类别/总楼层，例如 3/18层 -> 低楼层/18层。"""
    match = re.fullmatch(r"(地下室|低楼层|中楼层|高楼层|-?\d+)/([1-9]\d*)层", str(value).strip())
    if match is None:
        raise ValueError(f"无法识别楼层：{value!r}")
    floor, total = match.groups()
    total = int(total)

    # 原本只有类别的记录无法反推具体楼层，保留已有分类。
    if floor in FLOOR_CODES:
        return f"{floor}/{total}层"

    current = int(floor)
    if current > total:
        raise ValueError(f"当前楼层超过总楼层：{value!r}")
    # 使用整数比较，避免 0.3 和 0.7 的浮点边界问题。
    if current <= 0:
        category = "地下室"
    elif 10 * current <= 3 * total:
        category = "低楼层"
    elif 10 * current < 7 * total:
        category = "中楼层"
    else:
        category = "高楼层"
    return f"{category}/{total}层"


def fix_data(source: str | Path = SOURCE_PATH, output: str | Path = DATA_PATH) -> dict[str, int]:
    """仅修改九张工作表的楼层列，另存新文件，返回每张表的修改数。"""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("输出路径不能与原始数据路径相同")
    workbook = load_workbook(source)
    changes = {}
    try:
        for sheet in workbook.worksheets:
            headers = [cell.value for cell in sheet[1]]
            if headers.count("楼层") != 1:
                raise ValueError(f"{sheet.title} 缺少唯一的楼层字段")
            column = headers.index("楼层") + 1
            count = 0
            for (cell,) in sheet.iter_rows(min_row=2, min_col=column, max_col=column):
                try:
                    normalized = normalize_floor(cell.value)
                except ValueError as exc:
                    raise ValueError(f"{sheet.title}!{cell.coordinate}: {exc}") from exc
                if cell.value != normalized:
                    cell.value = normalized
                    count += 1
            changes[sheet.title] = count
        output.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(output)
    finally:
        workbook.close()
    return changes


def load_data(city: str, split: str, path: str | Path = DATA_PATH) -> pd.DataFrame:
    """读取一个城市的指定数据集，保留原有全部字段和行顺序。"""
    # 同时支持 _01_config.py 中的中文城市名和结果目录中的英文名。
    city = {name: cn for cn, name in CITY_DIRS.items()}.get(city, city)
    if city not in CITIES:
        raise ValueError(f"未知城市：{city}，可选城市：{CITIES}")
    if split not in SPLITS:
        raise ValueError(f"未知数据集：{split}，可选：{tuple(SPLITS)}")

    sheet_name = f"{city}_{SPLITS[split]}"
    df = pd.read_excel(path, sheet_name=sheet_name, dtype={ID_COLUMN: str})
    return df


def load_city_data(city: str, path: str | Path = DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """依次返回同城训练集、验证集、测试集，并检查房源编号不重叠。"""
    train = load_data(city, "train", path)
    validation = load_data(city, "validation", path)
    test = load_data(city, "test", path)
    return train, validation, test


def split_data(df: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """按明确指定的特征列返回 X、真实租金 y、房源 ID，原表不变。"""
    # 不默认使用所有列，避免真实租金及直接关联字段进入 Prompt。
    excluded = {ID_COLUMN, TARGET_COLUMN, "押金_元", "服务费_元", "中介费_元", "页面网址", "租房图片链接"}
    if not feature_columns or excluded.intersection(feature_columns):
        raise ValueError("请明确指定非空的预测特征，不能包含 ID、租金、费用或链接字段")
    return df.loc[:, feature_columns].copy(), df[TARGET_COLUMN].copy(), df[ID_COLUMN].copy()
