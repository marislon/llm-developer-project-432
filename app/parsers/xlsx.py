from io import BytesIO

from openpyxl import load_workbook

from app.parsers import Block


def parse_xlsx(data: bytes) -> list[Block]:
    workbook = load_workbook(BytesIO(data), read_only=True, data_only=True)
    blocks = []
    try:
        for page, sheet in enumerate(workbook.worksheets, start=1):
            rows = sheet.iter_rows(values_only=True)
            headers = next(rows, None)
            if headers is None:
                continue
            headers = [str(v).strip() if v is not None else "" for v in headers]
            for row in rows:
                values = [str(v).strip() if v is not None else "" for v in row]
                fields = [
                    f"{header}: {value}"
                    for header, value in zip(headers, values)
                    if header and value
                ]
                if fields:
                    blocks.append(Block(
                        "table", "; ".join(fields), page, sheet.title,
                        [headers, values],
                    ))
    finally:
        workbook.close()
    return blocks
