"""从已保存的三城 Zero-shot 结果计算单模型和共同样本指标。"""
import argparse
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone

import pandas as pd

from _01_config import CITIES, CITY_DIRS, DATA_PATH, RESULTS_DIR, MODEL_ALIASES
from _02_src._01_data_loader import ID_COLUMN, TARGET_COLUMN, load_data
from _02_src._04_llm_client import parse_rent
from _02_src._05_result_writer import ATTEMPTS_SHEET, TRUE_RENT_COLUMN, result_path


MODEL = MODEL_ALIASES["deepseek"]
PREDICTION = "DeepSeek 预测租金"
PRICING_URL = "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/"
CHINA_TIME = timezone(timedelta(hours=8))


def cost_cny(input_tokens, cached_tokens, output_tokens, utc_time):
    """按调用时间估算人民币费用。非工作日为闲时。"""
    local = datetime.fromisoformat(utc_time).astimezone(CHINA_TIME)
    peak = local.weekday() < 5 and (9 <= local.hour < 12 or 14 <= local.hour < 18)
    cached_tokens = cached_tokens or 0
    offpeak = (input_tokens - cached_tokens + 0.02 * cached_tokens + 4 * output_tokens) / 1_000_000
    return offpeak * (2 if peak else 1)


def usage_rows(sheet, model=MODEL):
    headers, *rows = sheet.values
    return [dict(zip(headers, row)) for row in rows if row[1] == model["name"]]


def read_results(city="上海", *, data_path=DATA_PATH, results_dir=RESULTS_DIR):
    from openpyxl import load_workbook

    path = result_path(city, results_dir=results_dir)
    with path.open("rb") as source_file:
        book = load_workbook(source_file, read_only=True, data_only=True)
        try:
            headers, *rows = book["predictions"].values
            predictions = pd.DataFrame(rows, columns=headers)
            attempts = {key: usage_rows(book[ATTEMPTS_SHEET], model) if ATTEMPTS_SHEET in book.sheetnames else []
                        for key, model in MODEL_ALIASES.items()}
        finally:
            book.close()
    source = load_data(city, "test", path=data_path)[[ID_COLUMN, TARGET_COLUMN]].rename(
        columns={TARGET_COLUMN: TRUE_RENT_COLUMN},
    )
    predictions = predictions[[ID_COLUMN, TRUE_RENT_COLUMN, *(m["name"] for m in MODEL_ALIASES.values())]]
    if set(source[ID_COLUMN]) != set(predictions[ID_COLUMN]):
        raise ValueError("测试集与结果表的房源编号集合不一致")
    detail = source.merge(predictions, on=ID_COLUMN, validate="one_to_one", how="left",
                          indicator=True, suffixes=("", "_saved"))
    if len(detail) != 400 or not detail["_merge"].eq("both").all():
        raise ValueError("测试集与结果表的 400 个房源编号不一致")
    if not detail[TRUE_RENT_COLUMN].eq(detail.pop(f"{TRUE_RENT_COLUMN}_saved")).all():
        raise ValueError("结果表中真实租金与原始测试集不一致")
    for model in MODEL_ALIASES.values():
        values = detail[model["name"]].dropna()
        if any(not math.isfinite(float(v)) or float(v) <= 0 for v in values):
            raise ValueError(f"{model['name']} 存在无效预测值")
    return path, detail.drop(columns="_merge"), attempts


def checked_metrics(y, predicted):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    if len(y) == 0:
        return {"RMSE": None, "MAE": None, "R²": None}
    errors = y - predicted
    squared = errors ** 2
    rmse, mae = math.sqrt(mean_squared_error(y, predicted)), mean_absolute_error(y, predicted)
    denominator = ((y - y.mean()) ** 2).sum()
    r_squared = r2_score(y, predicted, force_finite=False) if len(y) >= 2 and denominator > 0 else None
    actual = [rmse, mae]
    formula = [math.sqrt(squared.mean()), errors.abs().mean()]
    if r_squared is not None:
        actual.append(r_squared)
        formula.append(1 - squared.sum() / denominator)
    if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(actual, formula)):
        raise ValueError("sklearn 与公式独立计算的结果不一致")
    return {"RMSE": rmse, "MAE": mae, "R²": r_squared}


def evaluate(model_key="deepseek", city="上海", *, data_path=DATA_PATH, results_dir=RESULTS_DIR):
    from sklearn import __version__ as sklearn_version
    from openpyxl import load_workbook

    model = MODEL_ALIASES[model_key]
    path, matched, logs = read_results(city, data_path=data_path, results_dir=results_dir)
    prediction = PREDICTION if model_key == "deepseek" else f"{model['name']} 预测租金"
    detail = matched[[ID_COLUMN, TRUE_RENT_COLUMN, model["name"]]].rename(columns={model["name"]: prediction})
    attempts = logs[model_key]

    last = {a[ID_COLUMN]: a for a in attempts}
    if not set(last).issubset(detail[ID_COLUMN]):
        raise ValueError("请求日志存在测试集之外的编号")
    successful = [a[ID_COLUMN] for a in attempts if a["状态"] == "成功"]
    if len(set(successful)) != len(successful):
        raise ValueError("请求日志存在重复成功预测")
    response_ids = [a["响应 ID"] for a in attempts if a["响应 ID"]]
    if len(set(response_ids)) != len(response_ids):
        raise ValueError("请求日志存在重复响应 ID")
    status = []
    valid = detail[prediction].notna()
    if not set(successful).issubset(detail.loc[valid, ID_COLUMN]):
        raise ValueError("请求日志中的成功预测在主表缺失")
    legacy = set(detail.loc[valid, ID_COLUMN]) - set(successful)
    if legacy:
        print(f"注意：{len(legacy)} 条历史预测无成功日志，评价包含这些值，但无法核验原始回复或配置。")
    for house_id, rent in zip(detail[ID_COLUMN], detail[prediction]):
        if house_id in legacy:
            status.append("历史预测未核验")
            continue
        if house_id not in last:
            status.append("未处理")
            continue
        entry = last[house_id]
        raw_parts = [part for name, part in entry.items()
                     if isinstance(name, str) and name.startswith("原始输出 JSON") and part is not None]
        raw = json.loads("".join(raw_parts)) if raw_parts else None
        if pd.notna(rent):
            if entry["预测租金"] != rent or parse_rent(raw) != rent:
                raise ValueError(f"原始回复、请求日志和主表不一致：{house_id}")
            status.append("成功")
        elif not raw_parts:
            status.append(f"API/请求失败：{entry['状态']}")
        elif entry["结束原因"] in ("length", "content_filter"):
            status.append(f"回复不完整：{entry['结束原因']}")
        elif raw is None or not raw.strip() or raw.strip().upper() in ("NA", "N/A", "NAN"):
            status.append("NA 或空回复")
        else:
            status.append("非数字或无效租金")

    detail["绝对误差"] = (detail[TRUE_RENT_COLUMN] - detail[prediction]).abs()
    detail["平方误差"] = detail["绝对误差"] ** 2
    detail["预测状态"] = status
    scores = checked_metrics(detail.loc[valid, TRUE_RENT_COLUMN], detail.loc[valid, prediction])

    measured = [a for a in attempts if a["输入 Token"] is not None and a["输出 Token"] is not None]
    cost = (sum(cost_cny(a["输入 Token"], a["缓存命中 Token"], a["输出 Token"], a["UTC 时间"])
                for a in measured) if model_key == "deepseek" else None)
    returned = set(a["返回模型 ID"] for a in attempts if a["返回模型 ID"])
    summary = {
        "城市": CITY_DIRS[city],
        "模型": "DeepSeek" if model_key == "deepseek" else model["name"],
        "实际 Model ID": ", ".join(sorted(returned)) or "未收到模型回复",
        "Prompt": "Zero-shot",
        "测试样本总数": len(detail),
        "已处理数量": len(set(last) | legacy),
        "请求记录数": len(attempts),
        "有效预测数量": int(valid.sum()),
        "预测成功率": float(valid.mean()),
        "历史预测未核验数量": len(legacy),
        "失败数量": len(set(last) - set(detail.loc[valid, ID_COLUMN])),
        "未处理数量": len(detail) - len(set(last) | legacy),
        "API/请求失败数量": sum(s.startswith("API/请求失败") for s in status),
        "NA 或空回复数量": status.count("NA 或空回复"),
        "非数字或无效租金数量": status.count("非数字或无效租金"),
        "回复不完整数量": sum(s.startswith("回复不完整") for s in status),
        **scores,
        "输入 Token 总量": sum(a["输入 Token"] for a in measured),
        "缓存命中 Token 总量": sum(a["缓存命中 Token"] or 0 for a in measured),
        "输出 Token 总量": sum(a["输出 Token"] for a in measured),
        "总 Token 消耗": sum(a["输入 Token"] + a["输出 Token"] for a in measured),
        "推理 Token 总量（已含在输出中）": sum(a["推理 Token"] or 0 for a in measured),
        "API 总费用（人民币估算）": cost,
        "无 Token 用量的请求数": len(attempts) - len(measured),
        "scikit-learn 版本": sklearn_version,
        "定价来源": PRICING_URL if model_key == "deepseek" else None,
        "预测文件 SHA-256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "规范数据 SHA-256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
    }
    out = results_dir / "metrics" / CITY_DIRS[city] / f"{model_key}_zero_shot_metrics.xlsx"
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        detail.to_excel(writer, sheet_name="逐条预测结果", index=False, freeze_panes=(1, 1))
        pd.DataFrame(summary.items(), columns=["指标", "值"]).to_excel(
            writer, sheet_name="评价汇总", index=False, freeze_panes=(1, 0),
        )
    book = load_workbook(out, read_only=True, data_only=True)
    try:
        assert book.sheetnames == ["逐条预测结果", "评价汇总"]
        assert [row[0] for row in book["逐条预测结果"].iter_rows(min_row=2, values_only=True)] == list(detail[ID_COLUMN])
        saved = dict(book["评价汇总"].iter_rows(min_row=2, values_only=True))
        for metric in ("RMSE", "MAE", "R²", "API 总费用（人民币估算）"):
            if summary[metric] is not None:
                assert math.isclose(saved[metric], summary[metric], rel_tol=1e-12, abs_tol=1e-12)
    finally:
        book.close()
    print(json.dumps(summary, ensure_ascii=False))
    print(out)


def compare_common(model_keys, city="上海", *, data_path=DATA_PATH, results_dir=RESULTS_DIR):
    _, detail, _ = read_results(city, data_path=data_path, results_dir=results_dir)
    columns = [MODEL_ALIASES[key]["name"] for key in model_keys]
    if len(set(columns)) < 2 or len(set(columns)) != len(columns):
        raise ValueError("共同样本评价至少需要两个不同模型")
    common = detail[[ID_COLUMN, TRUE_RENT_COLUMN, *columns]].dropna(subset=columns)
    if common.empty:
        raise ValueError("所选模型没有共同有效预测，暂不生成对比表")
    summary = [
        {"模型": model, "共同有效样本数": len(common), **checked_metrics(common[TRUE_RENT_COLUMN], common[model])}
        for model in columns
    ]
    file = results_dir / "metrics" / CITY_DIRS[city] / ("common_" + "_".join(model_keys) + "_zero_shot_metrics.xlsx")
    file.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(file, engine="openpyxl") as writer:
        pd.DataFrame(summary).to_excel(writer, sheet_name="共同样本评价", index=False)
        common.to_excel(writer, sheet_name="共同有效房源", index=False)
    print(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model", choices=MODEL_ALIASES, default="deepseek")
    mode.add_argument("--common", choices=MODEL_ALIASES, nargs="+")
    parser.add_argument("--city", choices=CITIES, nargs="+", default=list(CITIES))
    args = parser.parse_args()
    for city in args.city:
        if args.common:
            compare_common(args.common, city)
        else:
            evaluate(args.model, city)
