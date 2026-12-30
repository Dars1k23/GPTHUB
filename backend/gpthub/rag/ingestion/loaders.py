import csv
from collections import Counter
from pathlib import Path
from hashlib import sha256
from uuid import uuid4
from io import BytesIO, StringIO
from charset_normalizer import from_bytes
from pypdf import PdfReader
from docx import Document as DocxDocument
from docx.text.paragraph import Paragraph
from docx.table import Table
from openpyxl import load_workbook
from gpthub.rag.models import Document


def create_document(
    path: Path,
    content_bytes: bytes,
    content: str,
    encoding: str | None = None,
    metadata: dict | None = None,
) -> Document:
    """Создаёт объект Document."""
    return Document(
        id=str(uuid4()),
        filename=path.name,
        file_type=path.suffix.lstrip(".").lower(),
        content=content,
        content_hash=sha256(content_bytes).hexdigest(),
        encoding=encoding,
        metadata=metadata if metadata is not None else {},
    )


def decode_text(content_bytes: bytes) -> tuple[str, str]:
    """Определяет кодировку и декодирует текст."""
    try:
        if content_bytes.startswith(b"\xef\xbb\xbf"):
            encoding = "utf-8-sig"
        else:
            encoding = "utf-8"

        content = content_bytes.decode(encoding)
    except UnicodeDecodeError:
        result = from_bytes(content_bytes).best()
        if result is None:
            raise ValueError("Не удалось определить кодировку")
        encoding = result.encoding
        content = str(result)
    return content, encoding


def load_text(path: Path) -> Document:
    """Загружает текстовый файл."""
    content_bytes = path.read_bytes()
    content, encoding = decode_text(content_bytes)
    return create_document(path, content_bytes, content, encoding)


def load_pdf(path: Path) -> Document:
    """Загружает PDF-файл."""
    content_bytes = path.read_bytes()
    reader = PdfReader(BytesIO(content_bytes))
    content = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return create_document(
        path,
        content_bytes,
        content,
        metadata={
            "page_count": len(reader.pages),
        },
    )


def load_docx(path: Path) -> Document:
    """Загружает DOCX-файл."""
    content_bytes = path.read_bytes()
    doc = DocxDocument(BytesIO(content_bytes))
    blocks = []
    for block in doc.iter_inner_content():
        if isinstance(block, Paragraph):
            blocks.append(block.text)
        elif isinstance(block, Table):
            rows = [" | ".join(cell.text for cell in row.cells) for row in block.rows]
            blocks.append("\n".join(rows))
    content = "\n\n".join(blocks)
    return create_document(
        path,
        content_bytes,
        content,
        metadata={
            "paragraph_count": len(doc.paragraphs),
            "table_count": len(doc.tables),
        },
    )


def load_csv(path: Path) -> Document:
    """Загружает CSV-файл."""
    content_bytes = path.read_bytes()
    text, encoding = decode_text(content_bytes)
    try:
        dialect = csv.Sniffer().sniff(
            text[:4096],
            delimiters=",;\t|",
        )
    except csv.Error:
        dialect = csv.excel

    # Читаем по позициям. В словаре два одинаковых заголовка затёрли бы
    # друг друга. Для повторов сохраняем исходное имя и номер столбца.
    reader = csv.reader(StringIO(text, newline=""), dialect=dialect)
    columns = next(reader, [])
    counts = Counter(columns)
    labels = [
        f"{name} [столбец {i}]" if counts[name] > 1 else name
        for i, name in enumerate(columns, 1)
    ]

    rows = []
    for row in reader:
        if not row:
            continue
        fields = [
            f"{name}: {row[i] if i < len(row) else ''}"
            for i, name in enumerate(labels)
        ]
        if len(row) > len(labels):
            fields.append(f"Extra values: {row[len(labels):]}")
        rows.append(" | ".join(fields))

    content = "\n".join(rows)
    return create_document(
        path,
        content_bytes,
        content,
        encoding=encoding,
        metadata={
            "row_count": len(rows),
            "columns": columns,
            "delimiter": dialect.delimiter,
        },
    )


def load_xlsx(path: Path) -> Document:
    """Загружает XLSX-файл."""
    content_bytes = path.read_bytes()
    workbook = load_workbook(
        BytesIO(content_bytes),
        read_only=True,
        data_only=True,
    )

    sheets_content = []
    sheet_names = workbook.sheetnames
    try:
        for sheet in workbook.worksheets:
            rows = []
            for row in sheet.iter_rows(values_only=True):
                if all(cell is None for cell in row):
                    continue
                rows.append(
                    " | ".join(str(cell) if cell is not None else "" for cell in row)
                )
            sheets_content.append(f"Sheet: {sheet.title}\n" + "\n".join(rows))
    finally:
        workbook.close()
    content = "\n\n".join(sheets_content)
    return create_document(
        path,
        content_bytes,
        content,
        metadata={
            "sheet_count": len(sheet_names),
            "sheets": sheet_names,
        },
    )


LOADERS = {
    # Документы и таблицы
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".csv": load_csv,
    ".tsv": load_csv,
    ".xlsx": load_xlsx,
    # Текстовые файлы
    ".txt": load_text,
    ".md": load_text,
    ".rst": load_text,
    ".log": load_text,
    # Исходный код
    ".py": load_text,
    ".js": load_text,
    ".ts": load_text,
    ".jsx": load_text,
    ".tsx": load_text,
    ".cpp": load_text,
    ".c": load_text,
    ".h": load_text,
    ".hpp": load_text,
    ".java": load_text,
    ".go": load_text,
    ".rs": load_text,
    ".swift": load_text,
    ".kt": load_text,
    ".cs": load_text,
    ".sh": load_text,
    ".r": load_text,
    ".sql": load_text,
    # Структурированные данные и конфигурации
    ".json": load_text,
    ".jsonl": load_text,
    ".xml": load_text,
    ".html": load_text,
    ".css": load_text,
    ".yaml": load_text,
    ".yml": load_text,
    ".toml": load_text,
    ".ini": load_text,
}


def load_document(path: str | Path) -> Document:
    """Загружает документ в зависимости от его типа."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    if not path.is_file():
        raise ValueError(f"Путь не является файлом: {path}")
    extension = path.suffix.lower()
    loader = LOADERS.get(extension)
    if loader is None:
        raise ValueError(f"Неподдерживаемый тип файла: {extension}")

    return loader(path)
