"""Consolidate the three verified zero-shot result workbooks without changing them."""
import json
import posixpath
import re
import sqlite3
import subprocess
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "_04_results"
OUT = RESULTS / "summary" / "zero_shot_all_cities.xlsx"
CITIES = {"Beijing": "北京", "Shanghai": "上海", "Xian": "西安"}
MODELS = ["GPT-5.6-Sol", "GLM-5.3-Flash", "DeepSeek-V4.1-Flash-1017", "Qwen3.8-Flash", "Hy4"]
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"

def require(ok, message):
    if not ok:
        raise ValueError(message)

def tag(n):
    return "{%s}%s" % (NS, n)

def colnum(ref):
    n = 0
    for c in re.match(r"[A-Z]+", ref).group():
        n = 26 * n + ord(c) - 64
    return n - 1

def colname(n):
    s = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s

def read_sheets(path):
    """Read literal XLSX cell values, including inline strings and shared strings."""
    with ZipFile(path) as z:
        book = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        targets = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(tag("t")))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        result = {}
        for item in book.find(tag("sheets")):
            target = targets[item.attrib["{%s}id" % REL]]
            target = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
            sheet = ET.fromstring(z.read(target))
            rows = []
            for row in sheet.find(tag("sheetData")):
                values = []
                for cell in row:
                    if cell.tag != tag("c"):
                        continue
                    i = colnum(cell.attrib["r"])
                    values.extend([None] * (i + 1 - len(values)))
                    require(cell.find(tag("f")) is None, f"Unexpected formula in source {path}")
                    typ = cell.get("t", "n")
                    val = cell.find(tag("v"))
                    raw = val.text if val is not None else None
                    if typ == "inlineStr":
                        value = "".join(t.text or "" for t in cell.iter(tag("t"))) or None
                    elif raw is None:
                        value = None
                    elif typ == "s":
                        value = shared[int(raw)]
                    elif typ == "n":
                        value = int(raw) if re.fullmatch(r"-?\d+", raw) else float(raw)
                    elif typ == "b":
                        value = bool(int(raw))
                    else:
                        value = raw
                    values[i] = value
                rows.append(values)
            result[item.attrib["name"]] = rows
        return result

def pad(row, n):
    require(len(row) <= n, "Row wider than header")
    return row + [None] * (n - len(row))

def xml(s):
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' + s).encode("utf-8")

def cell_text(value):
    return escape(str(value))

def worksheet(rows, widths, numeric_columns=()):
    n = len(rows[0])
    last = f"{colname(n - 1)}{len(rows)}"
    columns = "".join(f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>'
                      for i, w in enumerate(widths, 1))
    body = []
    for r, row in enumerate(rows, 1):
        require(len(row) == n, "Inconsistent output row width")
        cells = []
        for c, v in enumerate(row):
            if v is None:
                continue
            address = f"{colname(c)}{r}"
            style = 1 if r == 1 else (2 if c in numeric_columns else 0)
            if isinstance(v, bool):
                cells.append(f'<c r="{address}" s="{style}" t="b"><v>{int(v)}</v></c>')
            elif isinstance(v, (int, float)):
                cells.append(f'<c r="{address}" s="{style}"><v>{v}</v></c>')
            else:
                cells.append(f'<c r="{address}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{cell_text(v)}</t></is></c>')
        body.append(f'<row r="{r}"'+(' ht="30" customHeight="1"' if r == 1 else '')+'>'+''.join(cells)+'</row>')
    return xml(f'<worksheet xmlns="{NS}"><dimension ref="A1:{last}"/>'
               '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
               '<selection pane="bottomLeft" activeCell="A2" sqref="A2"/></sheetView></sheetViews>'
               '<sheetFormatPr defaultRowHeight="16"/><cols>'+columns+'</cols><sheetData>'+''.join(body)+
               f'</sheetData><autoFilter ref="A1:{last}"/></worksheet>')

def write_xlsx(path, sheets):
    names = list(sheets)
    types = '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    types += '<Default Extension="xml" ContentType="application/xml"/>'
    types += '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
    types += '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
    for i in range(1, len(names)+1):
        types += f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
    rels = ''.join(f'<Relationship Id="rId{i}" Type="{REL}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1,len(names)+1))
    rels += f'<Relationship Id="rId{len(names)+1}" Type="{REL}/styles" Target="styles.xml"/>'
    sheet_tags = ''.join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i,name in enumerate(names,1))
    styles = f'''<styleSheet xmlns="{NS}">
<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Calibri"/></font></fonts>
<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF23445C"/><bgColor indexed="64"/></patternFill></fill></fills>
<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="3"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyAlignment="1" applyFill="1" applyFont="1"><alignment wrapText="1" vertical="center"/></xf><xf numFmtId="3" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/></cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'''
    # Use general format for numeric values so decimal rent predictions are not hidden.
    styles = styles.replace('numFmtId="3"', 'numFmtId="0"')
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", xml(f'<Types xmlns="{CT}">{types}</Types>'))
        z.writestr("_rels/.rels", xml(f'<Relationships xmlns="{PKG}"><Relationship Id="rId1" Type="{REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>'))
        z.writestr("xl/workbook.xml", xml(f'<workbook xmlns="{NS}" xmlns:r="{REL}"><bookViews><workbookView/></bookViews><sheets>{sheet_tags}</sheets></workbook>'))
        z.writestr("xl/_rels/workbook.xml.rels", xml(f'<Relationships xmlns="{PKG}">{rels}</Relationships>'))
        z.writestr("xl/styles.xml", xml(styles))
        for i, (name, args) in enumerate(sheets.items(), 1):
            z.writestr(f"xl/worksheets/sheet{i}.xml", worksheet(*args))

def main():
    head = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    # When regenerated later, the source commit is the checked-out HEAD.
    pred, audit_groups, source = [], [], []
    pred_header = None
    base_attempt_header = None
    max_raw = 0
    for folder, city in CITIES.items():
        xlsx = RESULTS / "predictions" / folder / "0_shot.xlsx"
        dbpath = xlsx.with_suffix(".sqlite3")
        sheets = read_sheets(xlsx)
        p = sheets["predictions"]
        a = sheets["attempts"]
        markers = [row[0] for row in sheets["_journal_ids"]]
        require(len(p) == 401 and p[0][2:7] == MODELS, f"Wrong prediction schema: {city}")
        require(len(set(row[0] for row in p[1:])) == 400, f"Duplicate ID: {city}")
        require(len(a)-1 == len(markers) == len(set(markers)), f"Invalid journal markers: {city}")
        require(len(p[0]) == 8 and p[0][-1] == "提示词", f"Wrong prompt column: {city}")
        require(all(isinstance(v,(int,float)) and v>0 for row in p[1:] for v in row[1:7]), f"Missing predictions: {city}")
        require(all(isinstance(row[7],str) and row[7] for row in p[1:]), f"Missing prompt: {city}")
        if pred_header is None:
            pred_header = p[0]
        require(p[0] == pred_header, f"Prediction headers differ: {city}")
        pred.extend([[city]+row for row in p[1:]])
        db = sqlite3.connect(f"file:{dbpath.as_posix()}?mode=ro", uri=True)
        try:
            require(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), f"Corrupt DB: {city}")
            events = {eid: json.loads(payload) for eid,payload in db.execute("SELECT event_id,payload FROM events")}
        finally:
            db.close()
        require(set(markers) == set(events), f"SQLite and Excel event sets differ: {city}")
        width = len(a[0])
        if base_attempt_header is None:
            base_attempt_header = a[0][:14]
        require(a[0][:14] == base_attempt_header, f"Attempt headers differ: {city}")
        max_raw = max(max_raw, width-14)
        success = {}
        attempts = []
        for eid,row in zip(markers,a[1:],strict=True):
            row = pad(row,width)
            payload = events[eid]
            require(row[:14] == payload["values"], f"Attempt data mismatch: {city}/{eid}")
            require("".join(str(v) for v in row[14:] if v is not None) == (payload["raw"] or ""), f"Raw output mismatch: {city}/{eid}")
            hid,model,_,_,rent = row[:5]
            if rent is not None:
                key = (hid,model)
                require(key not in success or success[key] == rent, f"Conflicting prediction: {city}")
                success[key] = rent
            attempts.append((eid,row))
        require(len(success)==2000, f"Incomplete successful event set: {city}")
        for row in p[1:]:
            for model,rent in zip(MODELS,row[2:7],strict=True):
                require(success.get((row[0],model)) == rent, f"Prediction vs SQLite mismatch: {city}/{model}")
        audit_groups.append((city,attempts))
        source.append([city,400,len(success),len(events),f"https://github.com/cxy20251019-source/LLM-Rental-Predict/blob/{head}/_04_results/predictions/{folder}/0_shot.xlsx",f"https://github.com/cxy20251019-source/LLM-Rental-Predict/blob/{head}/_04_results/predictions/{folder}/0_shot.sqlite3"])
        print(f"{city}: 400 properties, {len(success)} predictions, {len(events)} attempts", flush=True)
    raw_headers = [f"原始输出 JSON（第 {i} 段）" for i in range(1,max_raw+1)]
    audit = [["城市",*base_attempt_header,*raw_headers,"SQLite事件ID"]]
    for city,attempts in audit_groups:
        audit.extend([[city,*pad(row,14+max_raw),eid] for eid,row in attempts])
    result = [["城市",*pred_header],*pred]
    sources = [["城市","测试房源数","有效预测数","API尝试数","源Excel","源SQLite"],*source]
    require(len(pred)==1200, "Unexpected combined property count")
    require(len({(r[0],r[1]) for r in pred})==1200, "Duplicate combined city/id")
    sheets = {
        "predictions": (result,[12,24,16,21,21,32,22,16,64],tuple(range(2,8))),
        "attempts": (audit,[12,24,31,29,38,16,40,28,38,16,16,18,16,16,25]+[42]*max_raw+[36],()),
        "sources": (sources,[12,18,18,18,65,65],(1,2,3)),
    }
    tmp = OUT.with_suffix(".tmp")
    write_xlsx(tmp,sheets)
    loaded = read_sheets(tmp)
    for name,(rows,_,_) in sheets.items():
        require([pad(r,len(rows[0])) for r in loaded[name]]==rows, f"Round-trip verification failed: {name}")
    tmp.replace(OUT)
    print(f"Verified {OUT.relative_to(ROOT)}: {len(pred)} rows, 6000 predictions, {len(audit)-1} attempts",flush=True)

if __name__ == "__main__":
    main()
