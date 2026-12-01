"""按城市、策略和 shots 保存预测 Excel，支持单写入者与断点续跑。"""
import hashlib
import json
import sqlite3
import uuid
from contextlib import closing
from io import BytesIO
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment

from _01_config import CITY_DIRS, MODELS, RESULTS_DIR, SHOTS, STRATEGIES, SAVE_MAX_RETRIES, SAVE_RETRY_DELAY
from _02_src._01_data_loader import ID_COLUMN, TARGET_COLUMN

TRUE_RENT_COLUMN = "真实租金"
PROMPT_COLUMN = "提示词"
ATTEMPTS_SHEET = "attempts"
JOURNAL_SHEET = "_journal_ids"
ATTEMPT_HEADERS = (
    ID_COLUMN, "模型", "请求模型 ID", "配置指纹", "预测租金", "状态",
    "返回模型 ID", "响应 ID", "结束原因", "输入 Token", "缓存命中 Token",
    "输出 Token", "推理 Token", "UTC 时间",
)


def result_path(city, shots=0, strategy=None, split="test", results_dir=RESULTS_DIR, *, test_layout=False):
    """同一个城市、数据集、策略和 shots 对应唯一结果文件。"""
    city = CITY_DIRS.get(city, city)
    if city not in CITY_DIRS.values():
        raise ValueError(f"未知城市：{city}")
    if split not in ("test", "validation"):
        raise ValueError("只支持测试集和验证集结果")
    if shots not in SHOTS:
        raise ValueError(f"不支持的 shots：{shots}")
    if test_layout and split != "test":
        raise ValueError("简化联调目录仅用于 test 数据集")
    folder = Path(results_dir) / city if test_layout else Path(results_dir) / ("predictions" if split == "test" else "validation") / city
    if shots == 0:
        if strategy is not None:
            raise ValueError("Zero-shot 不需要样本选择策略")
    else:
        if strategy not in STRATEGIES:
            raise ValueError("Few-shot 必须指定 random 或 similarity")
        if test_layout:
            return folder / f"{strategy}_{shots}_shot.xlsx"
        folder /= strategy
    return folder / f"{shots}_shot.xlsx"


def _positive_number(value):
    if isinstance(value, bool):
        raise ValueError("租金必须是有限正数")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("租金必须是有限正数") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError("租金必须是有限正数")
    return number


class ResultWriter:
    """一个结果文件只由一个实例负责写入；不在多个进程中并发保存。"""

    def __init__(self, city, data: pd.DataFrame, shots=0, strategy=None,
                 split="test", results_dir=RESULTS_DIR, *, test_layout=False, prompts=None,
                 model_names=None, journal=False):
        self.path = result_path(city, shots, strategy, split, results_dir, test_layout=test_layout)
        # 同一结果根目录的专用缓存，避免在城市结果目录生成临时 Excel。
        self.export_cache = Path(results_dir) / '.excel_export'
        self.model_names = tuple(model["name"] for model in MODELS) if model_names is None else tuple(model_names)
        base_headers = (ID_COLUMN, TRUE_RENT_COLUMN, *self.model_names)
        self.headers = (*base_headers, PROMPT_COLUMN) if prompts is not None else base_headers
        if not self.model_names or len(set(self.headers)) != len(self.headers):
            raise ValueError("模型列名为空、重复或与固定列冲突")

        # 先核对房源编号及真实租金，避免断点续跑时使用了另一批数据。
        expected = {}
        for raw_id, rent in data[[ID_COLUMN, TARGET_COLUMN]].itertuples(index=False, name=None):
            if pd.isna(raw_id) or not str(raw_id).strip():
                raise ValueError("房源编号不能为空")
            house_id = str(raw_id)
            if house_id in expected:
                raise ValueError(f"房源编号重复：{house_id}")
            expected[house_id] = _positive_number(rent)
        if not expected:
            raise ValueError("不能创建空结果表")

        if prompts is not None:
            if set(prompts) != set(expected):
                raise ValueError("提示词与房源编号集合不一致")
            for prompt in prompts.values():
                if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32767:
                    raise ValueError("提示词必须是非空文本，且不得超过 Excel 单元格长度限制")

        self._dirty = False
        self.journal_path = self.path.with_suffix('.sqlite3') if journal else None
        self._rows = {}
        self._columns = {name: i for i, name in enumerate(self.headers, start=1)}
        migrate_prompts = False
        if self.path.exists():
            # 先读入内存并关闭操作系统文件句柄，避免 Windows 自身文件锁。
            self.workbook = load_workbook(BytesIO(self.path.read_bytes()))
            self.sheet = self.workbook.active
            old_headers = tuple(cell.value for cell in self.sheet[1])
            if shots == 0:
                old_headers = self._update_legacy_model_headers(old_headers, base_headers)
            migrate_prompts = prompts is not None and old_headers == base_headers
            if old_headers != self.headers and not migrate_prompts:
                raise ValueError("已有结果表的列名与当前模型配置不一致")
            for row in self.sheet.iter_rows(min_row=2):
                house_id, rent = row[0].value, row[1].value
                if house_id is None:
                    raise ValueError("已有结果表存在空房源编号")
                house_id = str(house_id)
                if house_id in self._rows or house_id not in expected:
                    raise ValueError(f"已有结果表房源编号不匹配：{house_id}")
                if _positive_number(rent) != expected[house_id]:
                    raise ValueError(f"真实租金不匹配：{house_id}")
                for cell in row[2:len(base_headers)]:
                    if cell.value is not None:
                        _positive_number(cell.value)
                if prompts is not None and not migrate_prompts:
                    if row[len(base_headers)].value != prompts[house_id]:
                        raise ValueError(f"已有提示词与当前模板不一致：{house_id}，请使用新结果文件")
                self._rows[house_id] = row[0].row
            if set(self._rows) != set(expected):
                raise ValueError("已有结果表与当前数据的房源集合不一致")
        else:
            self.workbook = Workbook()
            self.sheet = self.workbook.active
            self.sheet.title = "predictions"
            self.sheet.append(self.headers)
            for house_id, rent in expected.items():
                self.sheet.append([house_id, rent])
                row_number = self.sheet.max_row
                self.sheet.cell(row_number, 1).data_type = "s"
                self.sheet.cell(row_number, 1).number_format = "@"
                self._rows[house_id] = row_number
            self.sheet.freeze_panes = "C2"
            self.sheet.column_dimensions["A"].width = 24
            self.sheet.column_dimensions["B"].width = 14
            for cell in self.sheet[1][2:]:
                self.sheet.column_dimensions[cell.column_letter].width = max(16, len(cell.value) + 2)
            self._dirty = True

        if prompts is not None and (migrate_prompts or self._dirty):
            # 提示词追加在最后一列，保持已有预测列的位置不变。
            column = self._columns[PROMPT_COLUMN]
            header = self.sheet.cell(1, column, PROMPT_COLUMN)
            self.sheet.column_dimensions[header.column_letter].width = 65
            for house_id, row in self._rows.items():
                cell = self.sheet.cell(row, column, prompts[house_id])
                cell.data_type = "s"
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                self.sheet.row_dimensions[row].height = 100
                if migrate_prompts and any(
                    self.sheet.cell(row, i).value is not None for i in range(3, len(base_headers) + 1)
                ):
                    cell.comment = Comment("旧预测对应的提示词由当前模板重新生成，未核验与原请求完全一致。", "ResultWriter")
            self._dirty = True
        if self.journal_path is not None:
            signature = hashlib.sha256(json.dumps(
                [list(self.headers), sorted(expected.items()),
                 sorted(prompts.items()) if prompts is not None else None],
                ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")).hexdigest()
            self._open_journal(signature)
        else:
            self.save()

    def _open_journal(self, signature):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.journal_path)) as db, db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, event_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)")
            old = db.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()
            if old is not None and old[0] != signature:
                raise ValueError(f"SQLite 历史数据、提示词或模型列与当前实验不一致：{self.journal_path}")
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('signature', ?)", (signature,))
            events = db.execute("SELECT event_id, payload FROM events ORDER BY seq").fetchall()
        applied = set()
        if JOURNAL_SHEET in self.workbook.sheetnames:
            applied = {row[0] for row in self.workbook[JOURNAL_SHEET].iter_rows(values_only=True)}
        for event_id, payload in events:
            if event_id not in applied:
                self._apply_attempt(json.loads(payload), event_id)

    def _journal_attempt(self, payload):
        event_id = uuid.uuid4().hex
        with closing(sqlite3.connect(self.journal_path)) as db, db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("INSERT INTO events (event_id, payload) VALUES (?, ?)",
                       (event_id, json.dumps(payload, ensure_ascii=True, allow_nan=False)))
        return event_id

    def _update_legacy_model_headers(self, old_headers, base_headers):
        """更新旧模型空列；旧模型有预测时停止，防止改名后混入实验。"""
        current = tuple(model["name"] for model in MODELS)
        if self.model_names != current:
            return old_headers
        retired = {"GLM-5.3": "GLM-5.3-Flash", "Qwen3.8-Max": "Qwen3.8-Flash", "Hy4": "Hy4-Flash"}
        legacy = (*base_headers[:2], *(retired.get(name, name) for name in current))
        suffix = (PROMPT_COLUMN,) if old_headers[-1:] == (PROMPT_COLUMN,) else ()
        extra = ("Llama-3.3-70B-Instruct",)
        if old_headers not in (legacy + suffix, legacy + extra + suffix):
            return old_headers
        changed = [i for i, name in enumerate(old_headers, 1)
                   if name in retired.values() or name in extra]
        for row in self.sheet.iter_rows(min_row=2):
            if any(row[i - 1].value is not None for i in changed):
                raise ValueError("旧结果表含已退役模型的预测，请先归档该表，以免混用模型版本")
        if old_headers == legacy + extra + suffix:
            self.sheet.delete_cols(len(base_headers) + 1)
            if suffix:
                column = self.sheet.cell(1, len(base_headers) + 1).column_letter
                self.sheet.column_dimensions[column].width = 65
        for column, name in enumerate(base_headers, 1):
            self.sheet.cell(1, column).value = name
        self._dirty = True
        return base_headers + suffix

    def pending_ids(self, model_name):
        """返回指定模型尚未写入预测值的房源编号。"""
        if model_name not in self.model_names:
            raise ValueError(f"未知模型：{model_name}")
        column = self._columns[model_name]
        return [house_id for house_id, row in self._rows.items()
                if self.sheet.cell(row, column).value is None]

    def write_prediction(self, house_id, model_name, rent, save=True):
        """按 ID 写入有效预测；已有结果不允许被不同数值覆盖。"""
        house_id = str(house_id)
        if house_id not in self._rows:
            raise ValueError(f"未知房源编号：{house_id}")
        if model_name not in self.model_names:
            raise ValueError(f"未知模型：{model_name}")
        rent = _positive_number(rent)
        cell = self.sheet.cell(self._rows[house_id], self._columns[model_name])
        if cell.value is not None:
            if float(cell.value) != rent:
                raise ValueError(f"已有预测，不允许覆盖：{house_id} / {model_name}")
            if save:
                self.save()
            return False
        cell.value = rent
        self._dirty = True
        if save:
            self.save()
        return True

    def check_run_config(self, model_name, config_id):
        """同一模型的成功预测须使用相同的 API 端点与参数。"""
        recorded = set()
        if ATTEMPTS_SHEET in self.workbook.sheetnames:
            sheet = self.workbook[ATTEMPTS_SHEET]
            for house_id, name, _, saved_config, rent in sheet.iter_rows(min_row=2, max_col=5, values_only=True):
                if name == model_name and rent is not None:
                    if saved_config != config_id:
                        raise ValueError(f"{model_name} 的 API 端点或参数已变化，请核对原配置后再续跑")
                    recorded.add(house_id)
        legacy = set(self._rows) - set(self.pending_ids(model_name)) - recorded
        if legacy:
            print(f"{model_name} 有 {len(legacy)} 条历史预测缺少配置记录，保留原值但无法核验来源。", flush=True)

    def write_attempt(self, house_id, model, config_id, *, status, rent=None, response=None):
        """正式实验先提交 SQLite，再更新内存；独立调用仍支持立即导出 Excel。"""
        house_id = str(house_id)
        name = model["name"]
        if house_id not in self._rows or name not in self.model_names:
            raise ValueError(f"未知房源或模型：{house_id} / {name}")
        if rent is not None:
            rent = _positive_number(rent)
            old = self.sheet.cell(self._rows[house_id], self._columns[name]).value
            if old is not None and float(old) != rent:
                raise ValueError(f"已有预测，不允许覆盖：{house_id} / {name}")
        choice = response.choices[0] if response is not None and response.choices else None
        usage = getattr(response, "usage", None)
        values = [
            house_id, name, model["model"], config_id, rent, status,
            getattr(response, "model", None), getattr(response, "id", None),
            getattr(choice, "finish_reason", None),
            getattr(usage, "prompt_tokens", None),
            getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None),
            getattr(usage, "completion_tokens", None),
            getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ]
        raw = json.dumps(choice.message.content if choice else None, ensure_ascii=True) if response is not None else None
        payload = {"values": values, "raw": raw}
        event_id = self._journal_attempt(payload) if self.journal_path is not None else None
        self._apply_attempt(payload, event_id)
        if self.journal_path is None:
            self.save()

    def _apply_attempt(self, payload, event_id=None):
        values, content = payload["values"], payload["raw"]
        house_id, name, _, _, rent = values[:5]
        if rent is not None:
            self.write_prediction(house_id, name, rent, save=False)
        if ATTEMPTS_SHEET not in self.workbook.sheetnames:
            sheet = self.workbook.create_sheet(ATTEMPTS_SHEET)
            sheet.append(ATTEMPT_HEADERS)
            sheet.freeze_panes = "C2"
        else:
            sheet = self.workbook[ATTEMPTS_SHEET]
        sheet.append(values)
        if content is not None:
            for part, start in enumerate(range(0, len(content), 30000), 1):
                column = len(ATTEMPT_HEADERS) + part
                sheet.cell(1, column).value = f"原始输出 JSON（第 {part} 段）"
                sheet.cell(sheet.max_row, column, content[start:start + 30000])
        for cell in sheet[sheet.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"
        if event_id is not None:
            if JOURNAL_SHEET not in self.workbook.sheetnames:
                marker = self.workbook.create_sheet(JOURNAL_SHEET)
                marker.sheet_state = "hidden"
            else:
                marker = self.workbook[JOURNAL_SHEET]
            marker.append([event_id])
        self._dirty = True

    def save(self):
        """在专用缓存中暂存，原子替换正式表；正式实验失败时由 SQLite 恢复。"""
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.export_cache.mkdir(parents=True, exist_ok=True)
        # 正式实验的预测均已入 SQLite；暂存文件使用非 Excel 后缀。
        # 独立旧接口没有 SQLite，仍保留失败快照，但只放入缓存目录。
        suffix = ".tmp" if self.journal_path is not None else ".xlsx"
        with NamedTemporaryFile(dir=self.export_cache, prefix=f"{self.path.parent.name}_{self.path.stem}_",
                                suffix=suffix, delete=False) as tmp:
            temp_path = Path(tmp.name)
        keep_recovery = False
        try:
            self.workbook.save(temp_path)
            for attempt in range(SAVE_MAX_RETRIES + 1):
                try:
                    os.replace(temp_path, self.path)
                    self._dirty = False
                    return
                except PermissionError as exc:
                    if attempt == SAVE_MAX_RETRIES:
                        # 临时表已完整写入：保留它，避免丢掉已付费的预测结果。
                        detail = f"{exc!r}, winerror={getattr(exc, 'winerror', None)}"
                        if self.journal_path is not None:
                            raise PermissionError(
                                f"Excel 导出失败，旧文件未改变；预测记录已提交 {self.journal_path}。{detail}"
                            ) from exc
                        keep_recovery = True
                        raise PermissionError(
                            f"结果表替换失败。旧文件未改变；最新完整表已保存在 {temp_path}。"
                            f"请检查文件权限、占用及原始异常：{detail}"
                        ) from exc
                    print(
                        f"结果表暂时无法替换（{exc!r}，winerror={getattr(exc, 'winerror', None)}）。"
                        f"{SAVE_RETRY_DELAY:g} 秒后重试保存（{attempt + 1}/{SAVE_MAX_RETRIES}）",
                        flush=True,
                    )
                    time.sleep(SAVE_RETRY_DELAY)
        finally:
            if not keep_recovery:
                temp_path.unlink(missing_ok=True)
            try:
                self.export_cache.rmdir()  # 空缓存目录不保留；其他写入者正在使用时跳过。
            except OSError:
                pass
