"""One-based presentation exports; saved rows and internal identifiers stay intact."""
import csv
from io import BytesIO, StringIO
from pathlib import Path

from backend.config import settings


def display_id(value):
    """Convert an internal numeric detection ID only at the export boundary."""
    if value is None or value == "":
        return value
    return int(value) + 1


def presentation_export(result, format):
    """Return CSV/Excel bytes without modifying any saved result or other values."""
    key = 'csv_path' if format == 'csv' else 'excel_path'
    path = Path(result[key]).resolve()
    if not path.is_relative_to(settings.outputs_dir.resolve()) or not path.is_file():
        raise FileNotFoundError('Saved measurement export is unavailable')
    if format == 'csv':
        source = StringIO(path.read_text(encoding='utf-8-sig'), newline='')
        reader = csv.DictReader(source)
        target = StringIO(newline='')
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if 'detection_id' in row:
                row['detection_id'] = display_id(row['detection_id'])
            writer.writerow(row)
        return target.getvalue().encode('utf-8-sig'), path.name, 'text/csv; charset=utf-8'
    if format != 'excel':
        raise ValueError('Unsupported measurement export format')
    from openpyxl import load_workbook
    book = load_workbook(BytesIO(path.read_bytes()))
    for sheet in book:
        # Includes the Local widths sheet: every displayed reference uses ID+1.
        for cell in sheet[1]:
            if cell.value == 'detection_id':
                for cells in sheet.iter_rows(min_row=2, min_col=cell.column, max_col=cell.column):
                    cells[0].value = display_id(cells[0].value)
    target = BytesIO()
    book.save(target)
    return target.getvalue(), path.name, 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
