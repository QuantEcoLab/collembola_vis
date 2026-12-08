import csv
from io import BytesIO, StringIO

import pytest
from openpyxl import Workbook, load_workbook

from backend.config import settings
from backend.services.measurement_export import presentation_export


def test_presentation_exports_shift_ids_in_all_sheets_without_changing_saved_results(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'outputs_dir', tmp_path)
    csv_path = tmp_path / 'measurements.csv'
    csv_path.write_text('detection_id,volume_mm3,warning\n0,0.125,Rub\n17,0.5,\n')
    book = Workbook()
    book.active.title = 'Measurements'
    book.active.append(['detection_id', 'volume_mm3'])
    book.active.append([0, .125])
    book.active.append([17, .5])
    widths = book.create_sheet('Local widths')
    widths.append(['detection_id', 'width_px'])
    widths.append([17, 9.])
    summary = book.create_sheet('Volume summary')
    summary.append(['total'])
    summary.append([.625])
    excel = tmp_path / 'measurements.xlsx'
    book.save(excel)
    before = [p.read_bytes() for p in (csv_path, excel)]
    result = {'csv_path': str(csv_path), 'excel_path': str(excel)}
    content, _, _ = presentation_export(result, 'csv')
    rows = list(csv.DictReader(StringIO(content.decode('utf-8-sig'))))
    assert [r['detection_id'] for r in rows] == ['1', '18']
    assert rows[0]['volume_mm3'] == '0.125' and rows[0]['warning'] == 'Rub'
    content, _, _ = presentation_export(result, 'excel')
    exported = load_workbook(BytesIO(content))
    assert exported['Measurements']['A2'].value == 1
    assert exported['Measurements']['A3'].value == exported['Local widths']['A2'].value == 18
    assert exported['Measurements']['B2'].value == .125
    assert exported['Volume summary']['A2'].value == .625
    assert [p.read_bytes() for p in (csv_path, excel)] == before


def test_export_rejects_paths_outside_saved_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'outputs_dir', tmp_path / 'outputs')
    other = tmp_path / 'other.csv'
    other.write_text('detection_id\n0\n')
    with pytest.raises(FileNotFoundError):
        presentation_export({'csv_path': str(other)}, 'csv')


def test_export_route_authenticates_and_serves_one_based_ids_in_memory(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend.auth import get_current_user
    from backend.jobs.models import JobStatus
    from backend.routers import contours as router
    from backend.services.centerline_measurement import METHOD
    monkeypatch.setattr(settings, 'outputs_dir', tmp_path)
    path = tmp_path / 'measurements.csv'
    path.write_text('detection_id,volume_mm3\n0,0.125\n')
    before = path.read_bytes()
    job = SimpleNamespace(status=JobStatus.COMPLETED, result={'measurement_method': METHOD, 'csv_path': str(path)})
    monkeypatch.setattr(router, 'job_manager', SimpleNamespace(get=lambda key: job if key == 'saved' else None))
    app = FastAPI();app.include_router(router.router)
    with TestClient(app) as client:
        assert client.get('/api/contours/export/saved').status_code == 401
        app.dependency_overrides[get_current_user] = lambda: 'reviewer'
        response = client.get('/api/contours/export/saved?format=csv')
        assert response.status_code == 200
        assert '1,0.125' in response.content.decode('utf-8-sig')
        assert 'attachment' in response.headers['content-disposition']
        assert client.get('/api/contours/export/missing').status_code == 404
        assert client.get('/api/contours/export/saved?format=other').status_code == 422
    assert path.read_bytes() == before


def test_project_zip_uses_same_presentation_ids_without_rewriting_csv(tmp_path, monkeypatch):
    import asyncio
    import zipfile
    from types import SimpleNamespace
    from backend.routers import projects
    from backend.services.centerline_measurement import METHOD
    monkeypatch.setattr(settings, 'outputs_dir', tmp_path)
    path = tmp_path / 'measurements.csv'
    path.write_text('detection_id,volume_mm3\n0,0.125\n')
    before = path.read_bytes()
    monkeypatch.setattr(projects, '_require_owner', lambda *args: {'name': 'review', 'images': [
        {'image_id': 'image', 'measurement_job_id': 'saved'}]})
    job = SimpleNamespace(result={'measurement_method': METHOD, 'csv_path': str(path)})
    monkeypatch.setattr(projects, 'job_manager', SimpleNamespace(get=lambda key: job))
    response = asyncio.run(projects.download_results_zip('project', 'reviewer'))
    with zipfile.ZipFile(BytesIO(response.body)) as archive:
        content = archive.read('measurements.csv').decode('utf-8-sig')
    assert '1,0.125' in content
    assert path.read_bytes() == before
