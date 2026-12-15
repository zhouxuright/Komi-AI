"""
Copyright 2024-2026 Komi AI

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""多格式文档文本抽取。

批量上传的知识库文件不止 PDF，但向量库只吃纯文本，所以这里统一把
docx / xlsx / doc / txt / md / csv 转成文字，再交给 ``create_text_source``
（分块 + 嵌入 + 建 Knowledge 行）。

刻意不引入 python-docx / openpyxl：docx 和 xlsx 本质是 zip + XML，用标准库
就能取出段落和单元格，省掉两个依赖、也免了部署时重新装包。代价是不保留样式，
但知识库只关心文字。旧版 .doc 是 OLE2 二进制，只能做尽力而为的文本扫描，
解析不出内容时明确报错让用户另存为 .docx。
"""

import csv
import io
import re
import zipfile
from typing import List, Optional
from xml.etree import ElementTree

from app.core.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = (
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".txt",
    ".md",
    ".markdown",
    ".csv",
)

# 单个文件的文本上限：约 700 字一块，50 万字 ≈ 800 个 chunk，再长就只是拖慢
# 嵌入而不是提升召回。
MAX_TEXT_CHARS = 500_000
_MAX_SHEET_ROWS = 5_000

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_S_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG_REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"

# .doc 文本扫描：中文/英文/常见标点算正文，其余当二进制噪声。
_DOC_TEXT_CHARS = re.compile(
    r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffefA-Za-z0-9"
    r"\s!-/:-@\[-`{-~]"
)


def _clip(text: str) -> str:
    text = (text or "").strip()
    return text[:MAX_TEXT_CHARS]


def _decode_text(content: bytes) -> str:
    """Decode a plain-text file, trying UTF-8 then common Chinese encodings."""
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            return content.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return content.decode("utf-8", errors="ignore")


def _extract_docx(content: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        try:
            xml_bytes = archive.read("word/document.xml")
        except KeyError as exc:
            raise ValueError("Not a valid .docx file (missing word/document.xml)") from exc

    root = ElementTree.fromstring(xml_bytes)
    lines: List[str] = []
    for paragraph in root.iter(f"{_W_NS}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{_W_NS}t")).strip()
        if text:
            lines.append(text)
    return "\n".join(lines)


def _cell_text(cell, shared_strings: List[str]) -> str:
    cell_type = cell.get("t")
    if cell_type == "inlineStr":
        node = cell.find(f"{_S_NS}is")
        return "".join(t.text or "" for t in node.iter(f"{_S_NS}t")) if node is not None else ""

    value = cell.find(f"{_S_NS}v")
    if value is None or value.text is None:
        return ""
    raw = value.text
    if cell_type == "s":
        try:
            return shared_strings[int(raw)]
        except (ValueError, IndexError):
            return ""
    return raw


def _sheet_names(archive: zipfile.ZipFile) -> dict:
    """Map worksheet part name (xl/worksheets/sheet1.xml) -> sheet display name."""
    try:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        rels = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    except (KeyError, ElementTree.ParseError):
        return {}

    targets = {
        rel.get("Id"): rel.get("Target", "")
        for rel in rels.iter(f"{_PKG_REL_NS}Relationship")
    }
    names = {}
    for sheet in workbook.iter(f"{_S_NS}sheet"):
        target = targets.get(sheet.get(f"{_R_NS}id"), "")
        if not target:
            continue
        part = target.lstrip("/")
        if not part.startswith("xl/"):
            part = f"xl/{part}"
        names[part] = sheet.get("name") or ""
    return names


def _extract_xlsx(content: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.iter(f"{_S_NS}si"):
                shared.append("".join(t.text or "" for t in item.iter(f"{_S_NS}t")))

        sheet_names = _sheet_names(archive)
        worksheet_parts = sorted(
            name for name in archive.namelist()
            if name.startswith("xl/worksheets/") and name.endswith(".xml")
        )

        blocks: List[str] = []
        for part in worksheet_parts:
            title = sheet_names.get(part) or part.rsplit("/", 1)[-1].replace(".xml", "")
            rows: List[str] = []
            try:
                sheet_root = ElementTree.fromstring(archive.read(part))
            except ElementTree.ParseError:
                logger.warning(f"Skipping unparsable worksheet part: {part}")
                continue
            for row_index, row in enumerate(sheet_root.iter(f"{_S_NS}row")):
                if row_index >= _MAX_SHEET_ROWS:
                    rows.append("…（表格过长，已截断）")
                    break
                cells = [
                    _cell_text(cell, shared).strip()
                    for cell in row.iter(f"{_S_NS}c")
                ]
                line = " | ".join(cell for cell in cells if cell)
                if line:
                    rows.append(line)
            if rows:
                blocks.append(f"【工作表：{title}】\n" + "\n".join(rows))

    return "\n\n".join(blocks)


def _looks_like_text(run: str) -> bool:
    meaningful = sum(1 for ch in run if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")
    return len(run) >= 6 and meaningful >= len(run) * 0.5


def _extract_doc(content: bytes) -> str:
    """Best-effort text recovery from a legacy binary .doc (OLE2).

    Word 97 stores text as UTF-16LE (or single-byte for pure ASCII). Without an
    antiword/LibreOffice binary we scan the stream for printable runs; the result
    is good enough for FAQ drafting but loses tables and field codes, so callers
    should suggest .docx when it comes back empty.
    """
    runs: List[str] = []

    # UTF-16LE runs (any content with Chinese, and modern Word files).
    for match in re.finditer(rb"(?:[\x20-\x7e\x00\x0a\x0d]\x00|[\x00-\xff][\x4e-\x9f])+", content):
        chunk = match.group(0)
        if len(chunk) < 12:
            continue
        try:
            text = chunk.decode("utf-16-le", errors="ignore")
        except Exception:
            continue
        text = _DOC_TEXT_CHARS.sub("", text).strip()
        if _looks_like_text(text):
            runs.append(text)

    # Single-byte runs (ASCII-only documents).
    for match in re.finditer(rb"[\x20-\x7e\x0a\x0d]{16,}", content):
        text = match.group(0).decode("latin-1", errors="ignore").strip()
        if _looks_like_text(text):
            runs.append(text)

    # Drop duplicates (the same text often appears in both scans) and binary noise.
    seen = set()
    lines: List[str] = []
    for run in runs:
        for line in re.split(r"[\r\n]+", run):
            line = " ".join(line.split())
            if len(line) < 6 or line in seen:
                continue
            seen.add(line)
            lines.append(line)
    return "\n".join(lines)


def _cell_value(value) -> str:
    """Format one xlrd cell value without trailing .0 noise."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _extract_xls(content: bytes) -> str:
    """Legacy BIFF .xls — needs xlrd (openpyxl only reads xlsx)."""
    try:
        import xlrd
    except ImportError as exc:  # pragma: no cover - deployment guard
        raise ValueError("服务端缺少 .xls 解析组件，请另存为 .xlsx 后上传") from exc

    try:
        workbook = xlrd.open_workbook(file_contents=content)
    except Exception as exc:
        raise ValueError("不是有效的 .xls 文件（可能已损坏或实际是 .xlsx）") from exc

    blocks: List[str] = []
    for sheet in workbook.sheets():
        rows: List[str] = []
        for row_index in range(min(sheet.nrows, _MAX_SHEET_ROWS)):
            values = [_cell_value(cell.value) for cell in sheet.row(row_index)]
            line = " | ".join(value for value in values if value)
            if line:
                rows.append(line)
        if sheet.nrows > _MAX_SHEET_ROWS:
            rows.append("…（表格过长，已截断）")
        if rows:
            blocks.append(f"【工作表：{sheet.name}】\n" + "\n".join(rows))
    return "\n\n".join(blocks)


def _extract_csv(content: bytes) -> str:
    text = _decode_text(content)
    rows: List[str] = []
    for index, row in enumerate(csv.reader(io.StringIO(text))):
        if index >= _MAX_SHEET_ROWS:
            rows.append("…（表格过长，已截断）")
            break
        line = " | ".join(cell.strip() for cell in row if cell.strip())
        if line:
            rows.append(line)
    return "\n".join(rows)


def extract_document_text(filename: str, content: bytes) -> str:
    """Convert an uploaded document into plain text.

    Raises ``ValueError`` with a user-facing message when the format is not
    supported or no text could be recovered (e.g. a scanned .doc).
    """
    if not content:
        raise ValueError("文件为空")

    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    try:
        if extension == ".docx":
            text = _extract_docx(content)
        elif extension == ".xlsx":
            text = _extract_xlsx(content)
        elif extension == ".xls":
            text = _extract_xls(content)
        elif extension == ".doc":
            text = _extract_doc(content)
        elif extension == ".csv":
            text = _extract_csv(content)
        elif extension in (".txt", ".md", ".markdown"):
            text = _decode_text(content)
        else:
            raise ValueError(f"不支持的文档格式：{extension or '未知'}")
    except zipfile.BadZipFile as exc:
        # .xls renamed to .xlsx, a truncated download, etc.
        raise ValueError(
            f"{filename} 不是有效的 {extension} 文件（可能扩展名与实际格式不符或文件损坏）"
        ) from exc

    text = _clip(text)
    if len(text.strip()) < 5:
        if extension == ".doc":
            raise ValueError("无法从该 .doc 中读取文字，请另存为 .docx 或 PDF 后重试")
        raise ValueError(f"未能从 {filename} 中提取到文字内容")
    return text


def text_title(filename: str) -> str:
    """Knowledge-source title for a document: the filename without its extension."""
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    return base.rsplit(".", 1)[0].strip() or base


def needs_text_extraction(filename: Optional[str]) -> bool:
    """True when the file must be converted to text instead of parsed as a PDF."""
    if not filename or "." not in filename:
        return True
    return not filename.lower().endswith(".pdf")
