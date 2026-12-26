"""逐个处理房源特征，再汇总为模型输入（研究计划第3节）。

读取原始 Excel 以保留准确楼层。特征处理不需要租金或训练模型。
"""
from dataclasses import dataclass
from datetime import date, datetime
import math
import re
from typing import Mapping

import pandas as pd


CITIES = ("北京", "上海", "西安")
ID_COLUMN = "房源编号"
TARGET_COLUMN = "租金"
MISSING = {"", "暂无数据", "未知", "未注明", "nan", "none", "<na>", "nat"}

# 特征分组对应研究计划的七组距离；后续回归模型也使用这一分组。
FEATURE_GROUPS = {
    "geography": ("district", "longitude", "latitude"),
    "area": ("area_m2",),
    "layout": ("bedrooms", "livingrooms", "bathrooms"),
    "quality": ("decorated", "near_metro", "resettlement"),
    "building": ("relative_floor", "total_floors", "floor_exact", "orientation", "elevator"),
    "amenities": ("amenities",),
    "contract": ("lease_term", "payment_method", "availability", "available_in_days",
                 "electricity", "water", "heating", "gas", "viewing"),
}
FEATURE_COLUMNS = ("city", "rental_type", "community",
                   *(col for group in FEATURE_GROUPS.values() for col in group))
METADATA_COLUMNS = ("listing_id", "source_position", "source_index", "maintenance_date",
                    "observation_date", "move_in_date", "current_floor", "floor_category")
REJECTED_COLUMNS = ("listing_id", "source_position", "reason")

PRICE_OR_ID = re.compile(
    r"https?://|www\.|[¥￥]\s*\d|\d[\d,.，]*\s*(?:千|万)?\s*(?:元|块)"
    r"|(?:租金|月租|押金|服务费|中介费)\s*[:：=]?\s*\d|\b[A-Z]{2}\d{12,}\b",
    re.IGNORECASE,
)


# 一、通用小工具：仅供下面的特征函数复用

def _text(value):
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return None if text.lower() in MISSING else text


def _safe_text(value):
    text = _text(value)
    return None if text is None or PRICE_OR_ID.search(text) else text


def _number(value, name, positive=False):
    try:
        number = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name}必须是有效数值") from None
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"{name}必须是{'正' if positive else '有限'}数值")
    return number


def _choice(value, allowed):
    text = _safe_text(value)
    return text if text in allowed else None


def _tokens(value, separator=r"[,，、;；|]+"):
    text = _text(value)
    if text is None:
        return None
    if text in ("无", "无配套", "无设施"):
        return frozenset()
    return frozenset(item.strip() for item in re.split(separator, text) if item.strip())


def _allowed_set(value, allowed, separator=r"[,，、;；|]+"):
    tokens = _tokens(value, separator)
    if tokens is None:
        return None
    known = tokens & allowed
    return known if known or not tokens else None


def _date(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(_text(value) or "")
    except ValueError:
        return None


# 二、逐个处理特征：每个函数负责一种原始属性

def parse_rental_type(value):
    """租赁方式：整租或合租，用于限制可比房源候选范围。"""
    result = _choice(value, {"整租", "合租"})
    if result is None:
        raise ValueError("租赁方式缺失或无法识别")
    return result


def parse_district(value):
    """行政区：保留安全文本，未知记为 None。"""
    return _safe_text(value)


def extract_community(title):
    """标题：只提取小区名称，不返回完整标题。"""
    match = re.search(r"[·•]\s*(.+?)\s+\d+(?:室|居室)", _text(title) or "")
    return _safe_text(match.group(1)) if match else None


def parse_coordinates(longitude, latitude):
    """地理位置：检查并返回 WGS84 经纬度。"""
    lng = _number(longitude, "WGS84经度")
    lat = _number(latitude, "WGS84纬度")
    if not -180 <= lng <= 180 or not -90 <= lat <= 90 or (lng == 0 and lat == 0):
        raise ValueError("WGS84坐标超出有效范围或为零点")
    return lng, lat


def parse_area(value):
    """面积：例如 68.00㎡ -> 68.0；对数变换留给4.1模型。"""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:㎡|m²|m2|平方米)?", _text(value) or "")
    if not match:
        raise ValueError("面积缺失或格式无法识别")
    return _number(match.group(1), "面积", positive=True)


def parse_layout(value):
    """户型：2室1厅1卫 -> (2, 1, 1)；3居室 -> (3, None, None)。"""
    text = _text(value)
    match = re.fullmatch(r"(\d+)(?:室|居室)(?:(\d+)厅)?(?:(\d+)卫)?", text or "")
    if match:
        rooms = [int(item) if item is not None else None for item in match.groups()]
    elif text == "开间":
        rooms = [0, None, None]  # 没有独立卧室
    else:
        raise ValueError("户型缺失或格式无法识别")
    return dict(zip(("bedrooms", "livingrooms", "bathrooms"), rooms))


def parse_tags(value):
    """标签：三个品质指标，0仅表示未标注，并非确认不存在。"""
    tags = _tokens(value)
    indicators = {"decorated": {"精装", "精装修"}, "near_metro": {"近地铁"},
                  "resettlement": {"动迁安置房", "安置房"}}
    return {key: None if tags is None else int(bool(tags & names))
            for key, names in indicators.items()}


def parse_floor(value):
    """楼层：精确楼层用 f/F；已有类别用 1/6、1/2、5/6。"""
    positions = {"地下室": 0.0, "低楼层": 1 / 6, "中楼层": 1 / 2, "高楼层": 5 / 6}
    missing = dict.fromkeys(("current_floor", "total_floors", "relative_floor", "floor_exact", "floor_category"))
    match = re.fullmatch(r"(地下室|低楼层|中楼层|高楼层|-?\d+)/([1-9]\d*)层", _text(value) or "")
    if not match:
        return missing
    floor, total = match.groups()
    total = int(total)
    if floor in positions:
        return {"current_floor": None, "total_floors": total,
                "relative_floor": positions[floor], "floor_exact": 0, "floor_category": floor}
    current = int(floor)
    if current > total:
        return missing
    relative = max(current / total, 0.0)
    category = ("地下室" if current <= 0 else "低楼层" if relative <= .3
                else "中楼层" if relative < .7 else "高楼层")
    return {"current_floor": current, "total_floors": total,
            "relative_floor": relative, "floor_exact": 1, "floor_category": category}


def parse_orientation(value):
    """朝向：南 北 -> frozenset({'南', '北'})。"""
    return _allowed_set(value, {"东", "南", "西", "北", "东南", "东北", "西南", "西北"}, r"[\s,，、/;；|]+")


def parse_binary(value):
    return {"有": 1, "无": 0}.get(_text(value))


def parse_elevator(value):
    """电梯：有 -> 1，无 -> 0，未知 -> None。"""
    return parse_binary(value)


def parse_amenities(value):
    """配套设施：转为集合，以便计算 Jaccard 距离。"""
    return _allowed_set(value, {"洗衣机", "空调", "衣柜", "电视", "冰箱",
                                "热水器", "床", "天然气", "暖气", "宽带"})


def parse_lease_term(value):
    """租期：保留安全类别文本。"""
    return _safe_text(value)


def parse_payment_method(value):
    """付款方式：月付、季付等类别，不保留金额。"""
    return _choice(value, {"月付", "双月付", "季付", "半年付", "年付"})


def parse_availability(value, observation_date=None):
    """入住：仅在真实观察日期已知时计算可入住天数。"""
    text, move_in, observed = _text(value), _date(value), _date(observation_date)
    if text == "随时入住":
        state, days = "随时入住", 0
    elif move_in is None:
        state, days = None, None
    elif observed is None:
        state, days = "指定日期入住", None
    else:
        days = max((move_in - observed).days, 0)
        state = "已可入住" if days == 0 else "未来可入住"
    return {"availability": state, "available_in_days": days, "move_in_date": move_in}


def parse_electricity(value):
    return _choice(value, {"民电", "商电"})


def parse_water(value):
    return _choice(value, {"民水", "商水"})


def parse_heating(value):
    return _choice(value, {"集中供暖", "自采暖", "无"})


def parse_gas(value):
    return parse_binary(value)


def parse_viewing(value):
    return _choice(value, {"随时可看", "需提前预约", "一般下班后可看", "只能周末看房"})


# 三、处理单条房源：只负责调用上述函数并拼接预测特征

def preprocess_property(row: Mapping, city: str, *, observation_date=None) -> dict:
    if city not in CITIES:
        raise ValueError("未知城市")
    lng, lat = parse_coordinates(row.get("wgs84_lng"), row.get("wgs84_lat"))
    floor = parse_floor(row.get("楼层"))
    availability = parse_availability(row.get("入住"), observation_date)
    features = {
        "city": city,
        "rental_type": parse_rental_type(row.get("租赁方式")),
        "community": extract_community(row.get("标题")),
        "district": parse_district(row.get("区县级")),
        "longitude": lng,
        "latitude": lat,
        "area_m2": parse_area(row.get("面积")),
        **parse_layout(row.get("房屋类型")),
        **parse_tags(row.get("标签")),
        **{key: floor[key] for key in ("relative_floor", "total_floors", "floor_exact")},
        "orientation": parse_orientation(row.get("朝向")),
        "elevator": parse_elevator(row.get("电梯")),
        "amenities": parse_amenities(row.get("配套设置")),
        "lease_term": parse_lease_term(row.get("租期")),
        "payment_method": parse_payment_method(row.get("付款方式")),
        **{key: availability[key] for key in ("availability", "available_in_days")},
        "electricity": parse_electricity(row.get("用电")),
        "water": parse_water(row.get("用水")),
        "heating": parse_heating(row.get("采暖")),
        "gas": parse_gas(row.get("燃气")),
        "viewing": parse_viewing(row.get("看房")),
    }
    return features


# 四、批量处理：把模型特征、真实租金和审计信息分别保存

@dataclass
class PreprocessedData:
    features: pd.DataFrame
    rent: pd.Series | None
    metadata: pd.DataFrame
    rejected: pd.DataFrame

    @property
    def log_rent(self):
        if self.rent is None:
            raise ValueError("当前数据不包含租金标签")
        return self.rent.map(math.log).rename("log_rent")


def _metadata(row, position, index, observation_date):
    floor = parse_floor(row.get("楼层"))
    return {
        "listing_id": _text(row.get(ID_COLUMN)),
        "source_position": position,
        "source_index": index,
        "maintenance_date": _date(row.get("维护时间")),
        "observation_date": _date(observation_date),
        "move_in_date": _date(row.get("入住")),
        "current_floor": floor["current_floor"],
        "floor_category": floor["floor_category"],
    }


def preprocess_dataframe(df: pd.DataFrame, city: str, *, require_target: bool = True,
                         observation_date=None, on_invalid: str = "skip") -> PreprocessedData:
    """逐行处理一个城市的一份数据；无效关键字段记录原因，不静默删除。

    require_target=False 时不读取租金。维护时间不作为真实观察时间。
    重复 ID 必须先审计；疑似重复房源和分组划分在后续实验中处理。
    """
    if city not in CITIES:
        raise ValueError("未知城市")
    if on_invalid not in ("skip", "raise"):
        raise ValueError("on_invalid 必须为 skip 或 raise")
    if observation_date is not None and _date(observation_date) is None:
        raise ValueError("observation_date 不是有效观察日期")
    required = {ID_COLUMN, "租赁方式", "面积", "房屋类型", "wgs84_lng", "wgs84_lat"}
    if require_target:
        required.add(TARGET_COLUMN)
    if not required.issubset(df.columns):
        raise ValueError(f"缺少必要字段：{sorted(required - set(df.columns))}")
    ids = df[ID_COLUMN].map(_text).dropna()
    if ids.duplicated().any():
        raise ValueError("同一数据分区存在重复房源编号，请先审计去重")

    features, rents, metadata, rejected = [], [], [], []
    for position, (index, row) in enumerate(df.iterrows()):
        listing_id = _text(row.get(ID_COLUMN))
        try:
            if listing_id is None:
                raise ValueError("房源编号缺失")
            feature = preprocess_property(row, city, observation_date=observation_date)
            rent = _number(row.get(TARGET_COLUMN), "租金", positive=True) if require_target else None
        except ValueError as exc:
            if on_invalid == "raise":
                raise ValueError(f"第 {position + 1} 条记录：{exc}") from exc
            rejected.append({"listing_id": listing_id, "source_position": position, "reason": str(exc)})
            continue
        features.append(feature)
        metadata.append(_metadata(row, position, index, observation_date))
        if require_target:
            rents.append(rent)

    return PreprocessedData(
        pd.DataFrame(features, columns=FEATURE_COLUMNS),
        pd.Series(rents, dtype=float, name="rent") if require_target else None,
        pd.DataFrame(metadata, columns=METADATA_COLUMNS),
        pd.DataFrame(rejected, columns=REJECTED_COLUMNS),
    )


def assert_disjoint_ids(*datasets: PreprocessedData) -> None:
    """确保分区之间不存在相同 ID（包含被排除房源），不代表已经排除重发房源。"""
    seen = set()
    for dataset in datasets:
        ids = set(dataset.metadata["listing_id"].dropna()) | set(dataset.rejected["listing_id"].dropna())
        if seen & ids:
            raise ValueError("数据分区之间存在重叠房源编号")
        seen.update(ids)
