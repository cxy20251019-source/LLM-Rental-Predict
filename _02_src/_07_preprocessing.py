"""新版研究计划第3节：三个城市共用的房屋结构化特征预处理。

本模块只做逐行解析，不训练模型、不学习类别词表或归一化尺度。
预测特征、真实租金和审计信息分别保存，禁止直接把原表作为模型输入。
应读取原始 Excel（未进行楼层分类的版本），以保留准确楼层。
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
FLOOR_POSITIONS = {"地下室": 0.0, "低楼层": 1 / 6, "中楼层": 1 / 2, "高楼层": 5 / 6}
DIRECTIONS = frozenset({"东", "南", "西", "北", "东南", "东北", "西南", "西北"})
AMENITIES = frozenset({"洗衣机", "空调", "衣柜", "电视", "冰箱", "热水器", "床", "天然气", "暖气", "宽带"})
QUALITY_TAGS = {
    "decorated": frozenset({"精装", "精装修"}),
    "near_metro": frozenset({"近地铁"}),
    "resettlement": frozenset({"动迁安置房", "安置房"}),
}

# 这些组决定后续模型的特征名称；城市和租赁方式用于分组/检索约束，
# 小区名称可用于社区划分及可选文本实验，不默认作为 Hedonic 回归变量。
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
FEATURE_COLUMNS = (
    "city", "rental_type", "community",
    *(column for group in FEATURE_GROUPS.values() for column in group),
)
METADATA_COLUMNS = (
    "listing_id", "source_position", "source_index", "maintenance_date",
    "observation_date", "move_in_date", "current_floor", "floor_category",
)
REJECTED_COLUMNS = ("listing_id", "source_position", "reason")

# 防止从可选文字字段中夹带价格、链接或房源编号；不把完整标题传给模型。
_PRICE_OR_IDENTIFIER = re.compile(
    r"https?://|www\.|[¥￥]\s*\d|\d[\d,.，]*\s*(?:千|万)?\s*(?:元|块)"
    r"|(?:租金|月租|押金|服务费|中介费)\s*[:：=]?\s*\d"
    r"|\b[A-Z]{2}\d{12,}\b",
    re.IGNORECASE,
)


@dataclass
class PreprocessedData:
    """同一行号在三个表中对应同一房源；仅 features 可进入预测器。

    features: 规范化、无标签的特征（缺失值保持 None/NaN）。
    rent: 真实月租金（元）；require_target=False 时为 None。
    metadata: 房源 ID、原始行位置、审计日期等；不进入预测器。
    rejected: 被排除的记录及原因，避免静默丢弃数据。
    """
    features: pd.DataFrame
    rent: pd.Series | None
    metadata: pd.DataFrame
    rejected: pd.DataFrame

    @property
    def log_rent(self) -> pd.Series:
        """需要时再取得对数标签，避免将零或负数传入 log。"""
        if self.rent is None:
            raise ValueError("当前数据不包含租金标签")
        return self.rent.map(math.log).rename("log_rent")


def _text(value) -> str | None:
    """将真实缺失值和平台的缺失占位符统一为 None。"""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return None if text.lower() in MISSING else text


def _safe_text(value) -> str | None:
    text = _text(value)
    return None if text is None or _PRICE_OR_IDENTIFIER.search(text) else text


def _number(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name}必须是有效数值")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name}必须是有效数值") from None
    if not math.isfinite(number):
        raise ValueError(f"{name}必须是有限数值")
    return number


def _positive(value, name: str) -> float:
    number = _number(value, name)
    if number <= 0:
        raise ValueError(f"{name}必须大于0")
    return number


def parse_area(value) -> float:
    """把 68.00㎡ 或已为数字的面积解析为平方米；排除无效面积。"""
    text = _text(value)
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:㎡|m²|m2|平方米)?", text or "")
    if not match:
        raise ValueError("面积缺失或格式无法识别")
    return _positive(match.group(1), "面积")


def parse_layout(value) -> dict:
    """完整户型及部分户型；未知厅、卫数量保持缺失，不填0。"""
    text = _text(value)
    full = re.fullmatch(r"(\d+)室(\d+)厅(\d+)卫", text or "")
    if full:
        bedrooms, livingrooms, bathrooms = map(int, full.groups())
    else:
        # 例如合租房源 3居室，只有卧室数量已知。
        partial = re.fullmatch(r"(\d+)(?:室|居室)(?:(\d+)厅)?(?:(\d+)卫)?", text or "")
        if partial:
            bedrooms, livingrooms, bathrooms = (
                int(item) if item is not None else None for item in partial.groups()
            )
        elif text == "开间":
            # 开间没有独立卧室；未知厅、卫仍保持缺失。
            bedrooms, livingrooms, bathrooms = 0, None, None
        else:
            raise ValueError("户型缺失或格式无法识别")
    return {"bedrooms": bedrooms, "livingrooms": livingrooms, "bathrooms": bathrooms}


def parse_floor(value) -> dict:
    """保留实际楼层、总楼层和相对楼层；类别楼层采用计划中的近似值。

    地下/零层的相对位置置为0，使物理距离的分量处于[0, 1]。
    楼层可缺失；无效格式或当前楼层超过总楼层时不猜测。
    """
    missing = {"current_floor": None, "total_floors": None, "relative_floor": None,
               "floor_exact": None, "floor_category": None}
    text = _text(value)
    match = re.fullmatch(r"(地下室|低楼层|中楼层|高楼层|-?\d+)/([1-9]\d*)层", text or "")
    if not match:
        return missing
    floor, total = match.groups()
    total = int(total)
    if floor in FLOOR_POSITIONS:
        return {"current_floor": None, "total_floors": total,
                "relative_floor": FLOOR_POSITIONS[floor], "floor_exact": 0, "floor_category": floor}
    current = int(floor)
    if current > total:
        return missing
    relative = max(current / total, 0.0)
    category = ("地下室" if current <= 0 else "低楼层" if relative <= .3
                else "中楼层" if relative < .7 else "高楼层")
    return {"current_floor": current, "total_floors": total, "relative_floor": relative,
            "floor_exact": 1, "floor_category": category}


def _tokens(value, separator=r"[,，、;；|]+") -> frozenset[str] | None:
    text = _text(value)
    if text is None:
        return None
    if text in ("无", "无配套", "无设施"):
        return frozenset()
    return frozenset(token.strip() for token in re.split(separator, text) if token.strip())


def parse_tags(value) -> dict:
    """只提取三个经济品质标签；0表示未标注，不代表确认不存在。"""
    tags = _tokens(value)
    return {key: None if tags is None else int(bool(tags & names))
            for key, names in QUALITY_TAGS.items()}


def _parse_allowed_set(value, allowed, separator=r"[,，、;；|]+") -> frozenset[str] | None:
    tokens = _tokens(value, separator)
    if tokens is None:
        return None
    known = tokens & allowed
    # 明确没有设施时返回空集合；未知文本不得误判为空集合。
    return known if known or not tokens else None


def parse_amenities(value) -> frozenset[str] | None:
    return _parse_allowed_set(value, AMENITIES)


def parse_orientation(value) -> frozenset[str] | None:
    return _parse_allowed_set(value, DIRECTIONS, r"[\s,，、/;；|]+")


def parse_binary(value) -> int | None:
    """仅接受明确的有/无；未知类别保持缺失。"""
    return {"有": 1, "无": 0}.get(_text(value))


def extract_community(title) -> str | None:
    """从标题中提取小区名，不保留完整标题；无小区名则保持缺失。"""
    text = _text(title)
    match = re.search(r"[·•]\s*(.+?)\s+\d+(?:室|居室)", text or "")
    return _safe_text(match.group(1)) if match else None


def parse_coordinates(longitude, latitude) -> tuple[float, float]:
    """仅接受 WGS84 坐标；不使用另一套经纬度。"""
    lng = _number(longitude, "WGS84经度")
    lat = _number(latitude, "WGS84纬度")
    if not -180 <= lng <= 180 or not -90 <= lat <= 90 or (lng == 0 and lat == 0):
        raise ValueError("WGS84坐标超出有效范围或为零点")
    return lng, lat


def _date(value) -> date | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = _text(value)
    if text is None:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def parse_availability(value, observation_date=None) -> dict:
    """只有真实观察日期已知时才计算距可入住日的天数。

    维护日期不是观察日期；不能自动将维护日期用于此计算。
    """
    text = _text(value)
    move_in = _date(value)
    observed = _date(observation_date)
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


def _choice(value, allowed) -> str | None:
    text = _safe_text(value)
    return text if text in allowed else None


def _parse_property(row: Mapping, city: str, observation_date=None) -> tuple[dict, dict]:
    """返回特征和单独的审计字段；绝不读取租金或价格衍生字段。"""
    if city not in CITIES:
        raise ValueError("未知城市")
    rental_type = _choice(row.get("租赁方式"), {"整租", "合租"})
    if rental_type is None:
        raise ValueError("租赁方式缺失或无法识别")
    lng, lat = parse_coordinates(row.get("wgs84_lng"), row.get("wgs84_lat"))
    floor = parse_floor(row.get("楼层"))
    availability = parse_availability(row.get("入住"), observation_date)
    features = {
        "city": city,
        "rental_type": rental_type,
        "community": extract_community(row.get("标题")),
        "district": _safe_text(row.get("区县级")),
        "longitude": lng,
        "latitude": lat,
        "area_m2": parse_area(row.get("面积")),
        **parse_layout(row.get("房屋类型")),
        **parse_tags(row.get("标签")),
        "relative_floor": floor["relative_floor"],
        "total_floors": floor["total_floors"],
        "floor_exact": floor["floor_exact"],
        "orientation": parse_orientation(row.get("朝向")),
        "elevator": parse_binary(row.get("电梯")),
        "amenities": parse_amenities(row.get("配套设置")),
        "lease_term": _safe_text(row.get("租期")),
        "payment_method": _choice(row.get("付款方式"), {"月付", "双月付", "季付", "半年付", "年付"}),
        "availability": availability["availability"],
        "available_in_days": availability["available_in_days"],
        "electricity": _choice(row.get("用电"), {"民电", "商电"}),
        "water": _choice(row.get("用水"), {"民水", "商水"}),
        "heating": _choice(row.get("采暖"), {"集中供暖", "自采暖", "无"}),
        "gas": parse_binary(row.get("燃气")),
        "viewing": _choice(row.get("看房"), {"随时可看", "需提前预约", "一般下班后可看", "只能周末看房"}),
    }
    audit = {
        "maintenance_date": _date(row.get("维护时间")),
        "observation_date": _date(observation_date),
        "move_in_date": availability["move_in_date"],
        "current_floor": floor["current_floor"],
        "floor_category": floor["floor_category"],
    }
    return {column: features[column] for column in FEATURE_COLUMNS}, audit


def preprocess_property(row: Mapping, city: str, *, observation_date=None) -> dict:
    """单条房源特征解析，可用于无真实租金的待预测记录。"""
    return _parse_property(row, city, observation_date)[0]


def preprocess_dataframe(df: pd.DataFrame, city: str, *, require_target: bool = True,
                         observation_date=None, on_invalid: str = "skip") -> PreprocessedData:
    """处理一个城市的单一数据集，保留行序并隔离特征、标签和审计信息。

    observation_date: 可选真实观察日期（整批为同一天），默认未知。
    on_invalid: "skip" 记录并排除无效关键字段的行；"raise" 遇错立即停止。
    同一分区内重复 ID 直接报错，避免任意保留重复记录。
    分区间重复及疑似重复房源需要在后续数据划分阶段另外审计。
    """
    if city not in CITIES:
        raise ValueError(f"未知城市，请从 {CITIES} 中选择")
    if on_invalid not in ("skip", "raise"):
        raise ValueError("on_invalid 必须为 skip 或 raise")
    if observation_date is not None and _date(observation_date) is None:
        raise ValueError("observation_date 不是有效观察日期")
    required = {ID_COLUMN, "租赁方式", "面积", "房屋类型", "wgs84_lng", "wgs84_lat"}
    if require_target:
        required.add(TARGET_COLUMN)
    if not required.issubset(df.columns):
        raise ValueError(f"缺少必要字段：{sorted(required - set(df.columns))}")

    feature_rows, metadata_rows, rents, rejected_rows = [], [], [], []
    # 完整审计原表 ID，而不是只检查通过解析的记录。
    seen_ids = set()
    for position, (source_index, row) in enumerate(df.iterrows()):
        listing_id = _text(row.get(ID_COLUMN))
        if listing_id is not None:
            if listing_id in seen_ids:
                raise ValueError("同一数据分区存在重复房源编号，请先审计去重")
            seen_ids.add(listing_id)
        try:
            if listing_id is None:
                raise ValueError("房源编号缺失")
            features, audit = _parse_property(row, city, observation_date)
            rent = _positive(row.get(TARGET_COLUMN), "租金") if require_target else None
        except ValueError as exc:
            if on_invalid == "raise":
                raise ValueError(f"第 {position + 1} 条记录：{exc}") from exc
            rejected_rows.append({"listing_id": listing_id, "source_position": position, "reason": str(exc)})
            continue

        feature_rows.append(features)
        metadata_rows.append({"listing_id": listing_id, "source_position": position,
                              "source_index": source_index, **audit})
        if require_target:
            rents.append(rent)

    return PreprocessedData(
        features=pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS),
        rent=pd.Series(rents, dtype=float, name="rent") if require_target else None,
        metadata=pd.DataFrame(metadata_rows, columns=METADATA_COLUMNS),
        rejected=pd.DataFrame(rejected_rows, columns=REJECTED_COLUMNS),
    )


def assert_disjoint_ids(*datasets: PreprocessedData) -> None:
    """检查多个预处理后的分区是否包含相同房源 ID（包括被排除的记录）。

    这只检查完全相同的编号，不能证明不同编号不是同一物理房源。
    """
    seen = set()
    for dataset in datasets:
        ids = set(dataset.metadata["listing_id"].dropna())
        ids.update(dataset.rejected["listing_id"].dropna())
        if seen & ids:
            raise ValueError("数据分区之间存在重叠房源编号")
        seen.update(ids)
