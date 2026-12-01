"""一次性迁移 GLM/Qwen 至 Flash；保留其他模型的全部 SQLite 事件和预测。"""
import hashlib
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from _01_config import CITY_DIRS, MODELS, RESULTS_DIR
from _02_src._01_data_loader import ID_COLUMN, TARGET_COLUMN
from _02_src._05_result_writer import (
    ATTEMPT_HEADERS, ATTEMPTS_SHEET, JOURNAL_SHEET, PROMPT_COLUMN,
    TRUE_RENT_COLUMN, ResultWriter,
)

REPLACEMENTS = {
    "GLM-5.3": "GLM-5.3-Flash",
    "Qwen3.8-Max": "Qwen3.8-Flash",
}
IDS = {"glm-5.3": "glm-5.3-flash", "qwen3.8-max": "qwen3.8-flash"}
OLD_NAMES = tuple(m["name"] for m in MODELS)
NEW_NAMES = tuple(REPLACEMENTS.get(n, n) for n in OLD_NAMES)
REMOVED = set(REPLACEMENTS)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def signature(headers, expected, prompts):
    return hashlib.sha256(json.dumps(
        [list(headers), sorted(expected.items()), sorted(prompts.items())],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def read_events(db_path):
    with closing(sqlite3.connect(db_path)) as db:
        require(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), f"数据库损坏：{db_path}")
        meta = dict(db.execute("SELECT key, value FROM metadata"))
        events = db.execute("SELECT seq, event_id, payload FROM events ORDER BY seq").fetchall()
    return meta, events


def normalized(value):
    return None if value == "" else value


def migrate_city(source, city, staging):
    db_path = source.with_suffix(".sqlite3")
    require(db_path.exists(), f"缺少 SQLite：{source}")
    require(not any(Path(str(db_path) + s).exists() for s in ("-wal", "-shm", "-journal")),
            f"发现活动 SQLite 辅助文件，请先结束预测：{db_path}")
    meta, events = read_events(db_path)
    old_headers = (ID_COLUMN, TRUE_RENT_COLUMN, *OLD_NAMES, PROMPT_COLUMN)
    new_headers = (ID_COLUMN, TRUE_RENT_COLUMN, *NEW_NAMES, PROMPT_COLUMN)
    book = load_workbook(source)
    try:
        require(book.active.title == "predictions", f"未知预测表：{source}")
        require(tuple(c.value for c in book.active[1]) == old_headers, f"旧模型列不符合预期：{source}")
        expected, prompts, old_predictions = {}, {}, {}
        for row in book.active.iter_rows(min_row=2, values_only=True):
            house_id = str(row[0])
            require(row[0] is not None and house_id not in expected, f"房源 ID 错误：{source}")
            expected[house_id] = float(row[1])
            prompts[house_id] = row[-1]
            for name, rent in zip(OLD_NAMES, row[2:-1], strict=True):
                if rent is not None:
                    old_predictions[house_id, name] = float(rent)
        require(len(expected) == 400, f"不是完整的 400 条测试房源：{source}")
        require(meta.get("signature") == signature(old_headers, expected, prompts),
                f"原 SQLite 签名和 Excel 不一致：{source}")
        payloads = {}
        successes = {}
        counts = {name: [0, 0] for name in OLD_NAMES}
        retained = []
        for seq, eid, payload in events:
            obj = json.loads(payload)
            values = obj["values"]
            house_id, name, model_id, config_id, rent = values[:5]
            require(house_id in expected and name in OLD_NAMES and len(values) == len(ATTEMPT_HEADERS),
                    f"未知事件：{source} / {eid}")
            payloads[eid] = obj
            counts[name][0] += 1
            if rent is not None:
                key = (house_id, name)
                require(key not in successes or successes[key] == float(rent), f"冲突预测：{key}")
                successes[key] = float(rent)
                counts[name][1] += 1
            if name not in REMOVED:
                retained.append((seq, eid, payload))

        # Excel 可能落后于数据库，但不能存在未入库的保留模型预测或尝试。
        for key, rent in old_predictions.items():
            if key[1] not in REMOVED:
                require(successes.get(key) == rent, f"Excel 中存在未入库的付费预测：{source} / {key}")
        marker_ids = (
            [r[0] for r in book[JOURNAL_SHEET].iter_rows(values_only=True)]
            if JOURNAL_SHEET in book.sheetnames else []
        )
        attempts = (
            list(book[ATTEMPTS_SHEET].iter_rows(min_row=2, values_only=True))
            if ATTEMPTS_SHEET in book.sheetnames else []
        )
        require(len(marker_ids) == len(attempts) and len(set(marker_ids)) == len(marker_ids),
                f"Excel 事件标记与尝试表不匹配：{source}")
        for eid, row in zip(marker_ids, attempts, strict=True):
            require(eid in payloads, f"Excel 事件在 SQLite 中不存在：{eid}")
            obj = payloads[eid]
            require(tuple(map(normalized, row[:len(ATTEMPT_HEADERS)])) ==
                    tuple(map(normalized, obj["values"])), f"Excel 事件内容与 SQLite 不一致：{eid}")
            raw = "".join(str(x) for x in row[len(ATTEMPT_HEADERS):] if x is not None)
            require(raw == (obj["raw"] or ""), f"Excel 原始响应与 SQLite 不一致：{eid}")
    finally:
        book.close()

    data = pd.DataFrame({ID_COLUMN: list(expected), TARGET_COLUMN: list(expected.values())})
    # 使用项目自己的 ResultWriter 建立新签名、工作簿结构及新数据库。
    kw = dict(results_dir=staging, prompts=prompts, model_names=NEW_NAMES, journal=True)
    initial = ResultWriter(city, data, **kw)
    with closing(sqlite3.connect(initial.journal_path)) as db, db:
        for key, value in meta.items():
            if key != "signature":
                db.execute("INSERT INTO metadata(key, value) VALUES (?, ?)", (key, value))
        db.executemany("INSERT INTO events(seq,event_id,payload) VALUES (?,?,?)", retained)
    initial.workbook.close()
    rebuilt = ResultWriter(city, data, **kw)
    rebuilt.save()
    rebuilt.workbook.close()

    new_meta, new_events = read_events(rebuilt.journal_path)
    require(new_events == retained, f"保留的 SQLite 事件不完全一致：{source}")
    require(new_meta == {**meta, "signature": signature(new_headers, expected, prompts)},
            f"新 SQLite 签名错误：{source}")
    check = load_workbook(rebuilt.path)
    try:
        require(tuple(c.value for c in check.active[1]) == new_headers, f"新表头错误：{source}")
        actual = {}
        for row in check.active.iter_rows(min_row=2, values_only=True):
            house_id = str(row[0])
            require(house_id in expected and float(row[1]) == expected[house_id] and row[-1] == prompts[house_id],
                    f"原始租金或提示词变化：{house_id}")
            for name, rent in zip(NEW_NAMES, row[2:-1], strict=True):
                if rent is not None:
                    actual[house_id, name] = float(rent)
        require(actual == {k: v for k, v in successes.items() if k[1] not in REMOVED},
                f"保留预测不一致或 Flash 列非空：{source}")
        if retained:
            require([r[0] for r in check[JOURNAL_SHEET].iter_rows(values_only=True)] ==
                    [e[1] for e in retained], f"新 Excel 标记错误：{source}")
            rows = list(check[ATTEMPTS_SHEET].iter_rows(min_row=2, values_only=True))
            require(len(rows) == len(retained), f"新 Excel 尝试数错误：{source}")
            for (_, eid, _), row in zip(retained, rows, strict=True):
                obj = payloads[eid]
                require(tuple(map(normalized, row[:len(ATTEMPT_HEADERS)])) ==
                        tuple(map(normalized, obj["values"])), f"保留尝试改变：{eid}")
                require("".join(str(x) for x in row[len(ATTEMPT_HEADERS):] if x is not None) ==
                        (obj["raw"] or ""), f"保留原始响应改变：{eid}")
    finally:
        check.close()
    print(json.dumps({"city": city, "attempts_and_successes": counts,
                      "retained_events": len(retained)}, ensure_ascii=False), flush=True)
    return [(rebuilt.path, source), (rebuilt.journal_path, db_path)]


def main():
    config = ROOT / "_01_config.py"
    if set(REPLACEMENTS.values()).issubset(OLD_NAMES) and not REMOVED.intersection(OLD_NAMES):
        print("已迁移；不删除 Flash 结果。")
        return
    require(REMOVED.issubset(OLD_NAMES) and len(OLD_NAMES) == 5, "模型配置已变化，拒绝继续")
    sources = [RESULTS_DIR / "predictions" / city / "0_shot.xlsx" for city in CITY_DIRS.values()]
    expected_paths = {p for source in sources for p in (source, source.with_suffix(".sqlite3"))}
    actual_paths = {p for p in RESULTS_DIR.rglob("*") if p.is_file() and
                    p.suffix in (".xlsx", ".sqlite3") and ".excel_export" not in p.parts}
    require(actual_paths == expected_paths, "存在额外结果或缺失文件，拒绝不完整迁移")
    text = config.read_text(encoding="utf-8")
    for old, new in (*REPLACEMENTS.items(), *IDS.items()):
        require(text.count('"' + old + '"') == 1, f"模型配置不是预期版本：{old}")
        text = text.replace('"' + old + '"', '"' + new + '"')
    # 所有城市先在临时目录重建并逐条核验，再替换原文件。
    with TemporaryDirectory(prefix="flash_migration_", dir=ROOT) as temp:
        staging = Path(temp)
        replacements = []
        for city, source in zip(CITY_DIRS.values(), sources, strict=True):
            replacements.extend(migrate_city(source, city, staging))
        new_config = staging / "_01_config.py"
        new_config.write_text(text, encoding="utf-8")
        compile(text, str(config), "exec")
        for new, old in replacements:
            os.replace(new, old)
        os.replace(new_config, config)
    print("迁移完成：三城 SQLite 与 Excel 已核验，其他模型结果全部保留。", flush=True)


if __name__ == "__main__":
    main()
