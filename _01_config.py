"""实验参数集中配置；模型已配置，正式推理参数尚待确定。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# 用 python _03_main.py prepare-data 生成正式实验读取的楼层规范数据。
DATA_PATH = ROOT / "_01_data" / "三城数据_楼层规范.xlsx"
PROMPT_VERSION = "v2_geo"
# 正式结果统一使用原目录；续跑由数据、提示词和配置指纹检查保护。
RESULTS_DIR = ROOT / "_04_results"

CITIES = ("北京", "上海", "西安")
CITY_DIRS = {"北京": "Beijing", "上海": "Shanghai", "西安": "Xian"}
SPLITS = {"train": "训练", "validation": "验证", "test": "测试"}
DATASET = "test"
SHOTS = (0, 1, 5, 10, 20)
STRATEGIES = ("random", "similarity")

# 五个原有模型家族的 OpenAI-compatible API 配置。
# 固定非联网实验：不声明搜索或其他工具；支持显式关闭的厂商传入关闭参数。
# 配置本身不发送请求；本地 .env 中填写密钥和接口地址。
MODELS = (
    {
        "name": "GPT-5.6-Sol",
        "model": "gpt-5.6-sol",
        "api_key_env": "OPENAI_API_KEY",
        "base_url_env": "OPENAI_BASE_URL",
        "base_url": "https://api.openai.com/v1",
        # 不提供 tools 时默认不调用工具；不传冗余 tool_choice，兼容中转接口。
        "request_options": {},
    },
    {
        "name": "GLM-5.3-Flash",
        "model": "glm-5.3-flash",
        "api_key_env": "GLM_API_KEY",
        "base_url_env": "GLM_BASE_URL",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "request_options": {},
    },
    {
        "name": "DeepSeek-V4.1-Flash-1017",
        "model": "deepseek-flash",
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "base_url": "https://api.deepseek.com",
        "request_options": {"tool_choice": "none"},
    },
    {
        "name": "Qwen3.8-Flash",
        "model": "qwen3.8-flash",
        "api_key_env": "QWEN_API_KEY",
        "base_url_env": "QWEN_BASE_URL",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "request_options": {"extra_body": {"enable_search": False}},
    },
    {
        "name": "Hy4",
        "model": "hy4-flash",
        "api_key_env": "HUNYUAN_API_KEY",
        "base_url_env": "HUNYUAN_BASE_URL",
        "base_url": "https://tokenhub.tencentmaas.com/v1",
        "request_options": {},
    },
)

MODEL_ALIASES = {
    model["api_key_env"].removesuffix("_API_KEY").lower(): model
    for model in MODELS
}
LLM_TIMEOUT = 60.0  # 单次 API 请求超时（秒）
RANDOM_SEED = 42
CONCURRENCY = 30  # 每模型默认初始滚动并发额度
MAX_MODEL_CONCURRENCY = 80  # 普通模型硬上限；动态重分配也不得超过此值
MODEL_CONCURRENCY_CAPS = {
    "GPT-5.6-Sol": 30,
    "GLM-5.3-Flash": 30,
    "Hy4": 30,
}
MAX_RETRIES = 3  # API 首次请求失败后的额外重试次数
RETRY_BASE_DELAY = 2.0  # API 指数退避：2、4、8 秒
SAVE_MAX_RETRIES = 3  # Excel 被占用时的额外保存重试次数
SAVE_RETRY_DELAY = 5.0  # 每次保存重试间隔（秒）

# Prompt 原始字段白名单；增减字段时同步修改 format_property 模板。
FEATURE_COLUMNS = (
    "标题", "房屋类型", "标签", "租赁方式", "面积", "楼层",
    "用电", "用水", "采暖", "朝向", "电梯", "配套设置",
    "区县级", "wgs84_lng", "wgs84_lat", "燃气", "看房", "租期", "入住",
)

# 正式实验统一使用中文；英文仅供后续对照实验按需启用。
PROMPT_LANGUAGE = "zh"
