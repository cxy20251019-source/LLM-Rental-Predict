"""合并旧版 Zero-shot 临时快照，输出待人工核对的新文件，不覆盖原文件。"""
import argparse
import sys
from collections import Counter
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

from openpyxl import load_workbook

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _01_config import CITY_DIRS, RESULTS_DIR
from _02_src._05_result_writer import ATTEMPTS_SHEET, ATTEMPT_HEADERS, JOURNAL_SHEET, PROMPT_COLUMN
from _03_experiments._01_run_zero_shot import result_lock


def _trim(row):
    row = list(row)
    while row and row[-1] is None:
        row.pop()
    return tuple(row)


def _snapshot(book, source):
    if JOURNAL_SHEET in book.sheetnames:
        raise ValueError(f"{source.name} 已含新版本 SQLite 标记，不可用旧版恢复工具")
    sheet = book["predictions"] if "predictions" in book.sheetnames else book.active
    headers = tuple(cell.value for cell in sheet[1])
    if len(headers) < 3 or headers[:2] != ("房源编号", "真实租金") or len(set(headers)) != len(headers):
        raise ValueError(f"{source.name} 预测表列名不合法")
    rows = {}
    for row in sheet.iter_rows(min_row=2, max_col=len(headers), values_only=True):
        if row[0] is None or str(row[0]) in rows:
            raise ValueError(f"{source.name} 有空或重复房源编号")
        rows[str(row[0])] = row
    attempts = []
    attempt_headers = ()
    if ATTEMPTS_SHEET in book.sheetnames:
        log = book[ATTEMPTS_SHEET]
        attempt_headers = _trim(next(log.values))
        if attempt_headers[:len(ATTEMPT_HEADERS)] != ATTEMPT_HEADERS:
            raise ValueError(f"{source.name} attempts 表结构不一致")
        attempts = [_trim(row) for row in log.iter_rows(min_row=2, values_only=True) if any(v is not None for v in row)]
        if any(len(row) < len(ATTEMPT_HEADERS) for row in attempts):
            raise ValueError(f"{source.name} 含不完整 attempts 记录")
    return sheet, headers, rows, attempt_headers, attempts


def recover(folder):
    folder = Path(folder)
    base = folder / "0_shot.xlsx"
    output = folder / "0_shot.recovered.xlsx"
    if not base.is_file():
        raise FileNotFoundError(base)
    if output.exists():
        raise FileExistsError(f"恢复候选已存在，请先备份或移走：{output}")
    if base.with_suffix(".sqlite3").exists():
        raise ValueError("已存在新版本 SQLite 日志；旧快照不得在新日志建立后直接合并，请先备份并核对。")
    sources = [base, *sorted(folder.glob("tmp*.xlsx"))]
    if len(sources) == 1:
        raise ValueError("没有找到旧版 tmp*.xlsx 快照")
    with result_lock(base), ExitStack() as stack:
        books = []
        for source in sources:
            book = load_workbook(BytesIO(source.read_bytes()))
            stack.callback(book.close)
            books.append(book)
        main_sheet, headers, rows, log_headers, base_attempts = _snapshot(books[0], base)
        models = [i for i in range(2, len(headers)) if headers[i] != PROMPT_COLUMN]
        merged = {key: list(row) for key, row in rows.items()}
        all_attempts = list(base_attempts)
        counts = Counter(base_attempts)
        configs = {}
        response_ids = {}
        conflicts = []
        for source, book in zip(sources, books):
            _, other_headers, other_rows, other_log_headers, other_attempts = _snapshot(book, source)
            if other_headers != headers or set(other_rows) != set(rows):
                raise ValueError(f"{source.name} 的列名或房源集合与原表不同")
            if other_log_headers:
                common = min(len(other_log_headers), len(log_headers))
                if other_log_headers[:common] != log_headers[:common]:
                    raise ValueError(f"{source.name} attempts 表头不一致")
                if len(other_log_headers) > len(log_headers):
                    log_headers = other_log_headers
            for key, row in other_rows.items():
                if any(row[i] != rows[key][i] for i in range(1, len(headers)) if i not in models):
                    raise ValueError(f"{source.name} 房源 {key} 的真实租金或提示词与原表不同")
                for i in models:
                    new = row[i]
                    old = merged[key][i]
                    if new is None:
                        continue
                    if old is None:
                        merged[key][i] = new
                    elif old != new:
                        conflicts.append(f"{key} / {headers[i]}: {old} != {new} ({source.name})")
            seen = Counter()
            for row in other_attempts:
                key, name, _, fingerprint, rent = row[:5]
                if str(key) not in rows or name not in [headers[i] for i in models]:
                    raise ValueError(f"{source.name} attempts 含未知房源或模型")
                if rent is not None:
                    if not fingerprint:
                        raise ValueError(f"{source.name} 成功预测缺少配置指纹")
                    if name in configs and configs[name] != fingerprint:
                        conflicts.append(f"{name} 的配置指纹不同 ({source.name})")
                    configs[name] = fingerprint
                    if other_rows[str(key)][headers.index(name)] != rent:
                        conflicts.append(f"{key} / {name}: attempts 与预测值不一致 ({source.name})")
                if row[7]:
                    response_key = (name, row[7])
                    if response_key in response_ids and response_ids[response_key] != row:
                        conflicts.append(f"{name} 响应 ID {row[7]} 的记录不一致")
                    response_ids[response_key] = row
                seen[row] += 1
                if seen[row] > counts[row]:
                    all_attempts.append(row)
                    counts[row] += 1
        if conflicts:
            raise ValueError("发现冲突，未生成或覆盖任何文件：\n" + "\n".join(dict.fromkeys(conflicts)))
        added = 0
        for row_number, row in enumerate(main_sheet.iter_rows(min_row=2, max_col=len(headers), values_only=True), 2):
            key = str(row[0])
            for i in models:
                if row[i] is None and merged[key][i] is not None:
                    main_sheet.cell(row_number, i + 1, merged[key][i])
                    added += 1
        if log_headers:
            if ATTEMPTS_SHEET not in books[0].sheetnames:
                log = books[0].create_sheet(ATTEMPTS_SHEET)
                log.freeze_panes = "C2"
            else:
                log = books[0][ATTEMPTS_SHEET]
            for i, value in enumerate(log_headers, 1):
                log.cell(1, i, value)
            for row in all_attempts[len(base_attempts):]:
                log.append(row)
                for cell in log[log.max_row]:
                    if isinstance(cell.value, str):
                        cell.data_type = "s"
        # 只创建新候选；即使意外并发创建同名文件也不会覆盖。
        with output.open("xb") as stream:
            try:
                books[0].save(stream)
            except BaseException:
                stream.close()
                output.unlink(missing_ok=True)
                raise
        print(f"核对 {len(sources)} 个快照，恢复 {added} 个预测值、{len(all_attempts)-len(base_attempts)} 条请求记录。")
        print(f"候选表：{output}。原表及所有临时文件均未修改；核对后备份原表并手动替换。")
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", required=True, choices=CITY_DIRS)
    args = parser.parse_args()
    try:
        recover(RESULTS_DIR / "predictions" / CITY_DIRS[args.city])
    except (OSError, ValueError) as exc:
        print(f"恢复停止：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
