"""Минимальный .xlsx (Office Open XML), без сторонних библиотек.

Excel открывает файл напрямую. .xls (BIFF) здесь не собираем: лимит 65536
строк и отдельная зависимость, а .xlsx открывается тем же Excel."""

from __future__ import annotations

import io
import zipfile
from typing import Any, Iterable, Optional, Sequence
from xml.sax.saxutils import escape

_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>
"""

_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>
"""

_WB_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>
"""


def _sheet_name(name: str) -> str:
    cleaned = "".join(ch for ch in (name or "Лист") if ch not in r":\/?*[]")
    cleaned = cleaned.strip() or "Лист"
    return cleaned[:31]


def _workbook_xml(sheet_name: str) -> str:
    title = escape(_sheet_name(sheet_name), {'"': "&quot;"})
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{title}" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )


def _cell(value: Any) -> str:
    if value is None or value == "":
        return "<c/>"
    if isinstance(value, bool):
        return _cell("да" if value else "нет")
    if isinstance(value, int) and not isinstance(value, bool):
        return f"<c><v>{value}</v></c>"
    if isinstance(value, float):
        return f"<c><v>{value}</v></c>"
    text = escape(str(value), {'"': "&quot;"})
    return f'<c t="inlineStr"><is><t xml:space="preserve">{text}</t></is></c>'


def _row(values: Sequence[Any]) -> str:
    return "<row>" + "".join(_cell(item) for item in values) + "</row>"


def _sheet_xml(headers: Optional[Sequence[str]], rows: Iterable[Sequence[Any]]) -> str:
    body = [_row(headers)] if headers is not None else []
    for row in rows:
        body.append(_row(row))
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>" + "".join(body) + "</sheetData>"
        "</worksheet>"
    )


def build_xlsx(
    headers: Optional[Sequence[str]],
    rows: Iterable[Sequence[Any]],
    *,
    sheet_name: str = "Данные",
) -> bytes:
    """Один лист: первая строка — заголовки (``None`` — без заголовка, сразу данные)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES)
        zf.writestr("_rels/.rels", _RELS)
        zf.writestr("xl/workbook.xml", _workbook_xml(sheet_name))
        zf.writestr("xl/_rels/workbook.xml.rels", _WB_RELS)
        zf.writestr("xl/worksheets/sheet1.xml", _sheet_xml(headers, rows))
    return buf.getvalue()
