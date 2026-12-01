"""按论文 4.1–4.3 构建中英文提示词，支持 zero-shot 和 few-shot。"""
import math
import re
from collections.abc import Iterable, Mapping

from _01_config import CITY_DIRS, FEATURE_COLUMNS, PROMPT_LANGUAGE

DIRECTIONS = {
    "东": "east", "南": "south", "西": "west", "北": "north",
    "东南": "southeast", "东北": "northeast", "西南": "southwest", "西北": "northwest",
}
FACILITIES = {
    "洗衣机": "washing machine", "空调": "air conditioner", "衣柜": "wardrobe",
    "电视": "TV", "冰箱": "refrigerator", "热水器": "water heater",
    "床": "bed", "天然气": "natural gas", "暖气": "heating radiators", "宽带": "broadband internet",
}
FLOORS = {"地下室": "basement", "低楼层": "low floor", "中楼层": "middle floor", "高楼层": "high floor"}
# 付款方式不进入 Prompt；押一付一虽来自标签，仍排除。
# 精装、近地铁、集中供暖、随时看房由对应专门字段处理。
OTHER_TAGS = {
    "公寓": "apartment", "动迁安置房": "resettlement housing",
    "双卫生间": "two bathrooms", "官方核验": "officially verified listing",
    "新上": "new listing", "月租": "monthly rental", "独立卫生间": "private bathroom",
    "独立阳台": "private balcony", "租住保障": "rental protection",
}
VIEWING = {
    "随时可看": "viewing anytime", "需提前预约": "appointment required",
    "一般下班后可看": "usually viewable after work", "只能周末看房": "weekend viewing only",
}
MISSING = {"", "暂无数据", "未知", "未注明", "nan", "none", "<na>", "nat"}


def _known(value):
    return str(value).strip().lower() not in MISSING


def _coordinate(value, bound):
    number = float(value)
    if not math.isfinite(number) or not -bound <= number <= bound:
        raise ValueError(f"无效 WGS84 坐标：{value!r}")
    return f"{number:.6f}"


def _binary(value, language):
    if value not in ("有", "无") and _known(value):
        raise ValueError(f"未知有无状态：{value!r}")
    return ({"有": "有", "无": "无"}.get(value, "未知") if language == "zh"
            else {"有": "yes", "无": "no"}.get(value, "unknown"))


def _term_en(value):
    if not _known(value):
        return "unknown"
    return (str(value).replace("个月", " month(s)").replace("年", " year(s)")
            .replace("以内", " or less").replace("以上", " or more")
            .replace("~", "–"))



def format_property(row: Mapping, language: str = PROMPT_LANGUAGE) -> str:
    """只读取白名单字段，将一条房源转换为指定语言的描述（不含租金）。"""
    if language not in ("zh", "en"):
        raise ValueError(f"不支持的提示词语言：{language}")
    data = {key: str(row[key]) for key in FEATURE_COLUMNS}
    # 从标题提取小区；保留中文专名，缺失时不猜测。
    match = re.search(r"·\s*(.+?)\s+\d+(?:室|居室)", data["标题"])
    community = match.group(1) if match else "not specified"
    area = re.fullmatch(r"(\d+(?:\.\d+)?)\s*㎡", data["面积"])
    floor = re.fullmatch(r"(地下室|低楼层|中楼层|高楼层)/([1-9]\d*)层", data["楼层"])
    if not area or not floor:
        raise ValueError("面积或楼层格式不正确，请先运行 python _03_main.py prepare-data")

    layout = re.fullmatch(r"(\d+)室(\d+)厅(\d+)卫", data["房屋类型"])
    shared_layout = re.fullmatch(r"(\d+)居室", data["房屋类型"])
    if layout:
        bedrooms, livingrooms, bathrooms = layout.groups()
        layout_text = f"{bedrooms} bedroom(s), {livingrooms} living room(s), and {bathrooms} bathroom(s)"
    elif shared_layout:
        layout_text = f"{shared_layout.group(1)} bedrooms in the dwelling; living room and bathroom counts not specified"
    else:
        raise ValueError(f"未知户型：{data['房屋类型']}")

    tags = {tag.strip() for tag in data["标签"].split(",")}
    amenities = {item.strip() for item in data["配套设置"].split(",")}
    listed = [english for chinese, english in FACILITIES.items() if chinese in amenities]
    district = data["区县级"] if _known(data["区县级"]) else ("未知" if language == "zh" else "unknown")
    longitude = _coordinate(data["wgs84_lng"], 180)
    latitude = _coordinate(data["wgs84_lat"], 90)
    gas = _binary(data["燃气"], language)
    gas_conflict = data["燃气"] == "无" and "天然气" in amenities
    viewing = data["看房"] if _known(data["看房"]) else "未知"
    term = data["租期"] if _known(data["租期"]) else "未知"
    occupancy = data["入住"] if _known(data["入住"]) else "未知"
    other_tags = [tag for tag in OTHER_TAGS if tag in tags]
    rental_type = {"整租": "entire-unit rental", "合租": "shared rental"}[data["租赁方式"]]
    heating = {"集中供暖": "central heating", "自采暖": "individual heating"}[data["采暖"]]
    electricity = {"民电": "residential electricity"}[data["用电"]]
    water = {"民水": "residential water supply", "商水": "commercial water supply"}.get(data["用水"], "not specified")
    orientation = ", ".join(DIRECTIONS[item] for item in data["朝向"].split())
    elevator = _binary(data["电梯"], language)
    decoration = "well-decorated" if "精装" in tags else "not specified"

    if language == "zh":
        community_zh = match.group(1) if match else "未注明"
        if layout:
            layout_zh = f"{bedrooms}室{livingrooms}厅{bathrooms}卫"
        else:
            layout_zh = f"{shared_layout.group(1)}居室，客厅和卫生间数量未注明"
        listed_zh = "、".join(name for name in FACILITIES if name in amenities)
        decoration_zh = "精装修" if "精装" in tags else "未知"
        return (
            f"房源所在小区：{community_zh}，行政区：{district}，WGS84经度：{longitude}，纬度：{latitude}。"
            f"房屋标注面积为{area.group(1)}平方米，位于一栋{floor.group(2)}层建筑的{floor.group(1)}。"
            f"租赁方式为{data['租赁方式']}，户型为{layout_zh}。"
            f"装修情况：{decoration_zh}。用电类型为{data['用电']}，用水类型为{data['用水']}，采暖方式为{data['采暖']}。"
            f"朝向为{'、'.join(data['朝向'].split())}，电梯：{elevator}。燃气：{gas}{'（配套设置另标注天然气，记录不一致）' if gas_conflict else ''}。"
            f"地铁情况：{'近地铁' if '近地铁' in tags else '未知'}。租期：{term}。看房：{viewing}。入住：{occupancy}。"
            f"已标注配套设施：{listed_zh or '未知'}。未列出的设施情况未知。"
            f"其他已标注房源标签：{'、'.join(other_tags) or '无其他明确标注'}。未标注标签的对应属性未知。"
        )

    return (
        f"The rental property is located in {community}, district: {district}, WGS84 longitude: {longitude}, latitude: {latitude}. "
        f"The listed area is {area.group(1)} square meters. "
        f"It is on a {FLOORS[floor.group(1)]} of a {floor.group(2)}-floor building. "
        f"The rental type is {rental_type}, with a layout of {layout_text}. "
        f"Decoration: {decoration}. Electricity: {electricity}. Water supply: {water}. Heating: {heating}. "
        f"Orientation: {orientation}. Elevator: {elevator}. Gas supply: {gas}{' (natural gas is listed among amenities; records conflict)' if gas_conflict else ''} . "
        f"Subway proximity: {'near a subway station' if '近地铁' in tags else 'unknown'}. Rental term: {_term_en(term)}. Viewing: {VIEWING.get(viewing, 'unknown' if not _known(viewing) else viewing)}. Move-in: {'anytime' if occupancy == '随时入住' else (occupancy if _known(occupancy) else 'unknown')}. "
        f"Listed amenities: {', '.join(listed) or 'unknown'}. Unlisted amenities are unknown. "
        f"Other listed tags: {', '.join(OTHER_TAGS[tag] for tag in other_tags) or 'none explicitly listed'}. Unlisted tags do not imply absence."
    )


def build_prompt(
    city: str,
    property_data: Mapping,
    examples: Iterable[Mapping] | None = None,
    language: str = PROMPT_LANGUAGE,
) -> str:
    """构建完整提示词；默认中文，examples=None 为 zero-shot。"""
    city_name = CITY_DIRS.get(city, city)
    if city_name not in CITY_DIRS.values():
        raise ValueError(f"未知城市：{city}")
    if language not in ("zh", "en"):
        raise ValueError(f"不支持的提示词语言：{language}")

    if language == "zh":
        city_zh = {name: cn for cn, name in CITY_DIRS.items()}[city_name]
        parts = [
            f"请根据房源属性预测中国{city_zh}市该房源的月租金（人民币元/月）。"
            "仅返回一个数字，不要输出单位、解释或其他内容。"
        ]
        if examples is not None:
            for i, example in enumerate(examples, start=1):
                parts.append(f"参考房源{i}：{format_property(example, language)} 真实月租金：{example['租金']}元。")
        parts.append(f"待预测房源：{format_property(property_data, language)}")
    else:
        parts = [
            f"Predict the monthly rent in {city_name}, China, in CNY, based on the property attributes. "
            "Return only one numerical rent value, without units or explanations."
        ]
        if examples is not None:
            for i, example in enumerate(examples, start=1):
                parts.append(f"Example {i}: {format_property(example, language)} True monthly rent: {example['租金']} CNY.")
        parts.append(f"Property to predict: {format_property(property_data, language)}")
    return "\n\n".join(parts)
