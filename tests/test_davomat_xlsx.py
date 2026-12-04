"""The monthly attendance grid (Davomat hisoboti) as Excel.

Pinned to the layout of the faceid.airi.uz sample HR already reads
(davomat_hisoboti_2026-11-01_2026-11-30.xlsx): header row 5, days from column D,
weekend columns shaded, every employee listed even on an empty month.
"""
from __future__ import annotations

import io
from datetime import date, datetime, timezone

import pytest
from sqlalchemy import delete

openpyxl = pytest.importorskip("openpyxl")

from fastapi.testclient import TestClient  # noqa: E402

from app.api.main import app  # noqa: E402
from app.config import settings  # noqa: E402
from app.core.security import COOKIE_NAME, sign_session  # noqa: E402
from app.db.models import DailyAttendance, Employee, PresenceStatus  # noqa: E402
from app.db.session import session_scope  # noqa: E402
from app.services import davomat_xlsx  # noqa: E402

START, END = date(2026, 11, 1), date(2026, 11, 30)     # 1 Nov 2026 is a Sunday


def _utc(d: date, hh: int, mm: int, ss: int = 0) -> datetime:
    return datetime(d.year, d.month, d.day, hh, mm, ss,
                    tzinfo=settings.tz).astimezone(timezone.utc)


@pytest.fixture
def people():
    with session_scope() as s:
        came = Employee(full_name="Aaa Grid Tester", external_id="GRID-1",
                        department="XLSX-TEST")
        absent = Employee(full_name="Bbb Grid Absent", external_id="GRID-2",
                          department="XLSX-TEST")
        s.add_all([came, absent])
        s.flush()
        d2, d3, d4 = date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4)
        s.add_all([
            DailyAttendance(employee_id=came.id, business_date=d2,
                            check_in_time=_utc(d2, 9, 9, 30),
                            check_out_time=_utc(d2, 18, 16, 40)),
            DailyAttendance(employee_id=came.id, business_date=d3,
                            check_in_time=_utc(d3, 8, 42), status="NO_CHECKOUT"),
            # Out for lunch, back in, final departure never seen.
            DailyAttendance(employee_id=came.id, business_date=d4,
                            check_in_time=_utc(d4, 9, 0), check_out_time=_utc(d4, 13, 0),
                            status="NO_CHECKOUT", presence=PresenceStatus.INSIDE),
        ])
        ids = [came.id, absent.id]
    yield ids
    with session_scope() as s:
        s.execute(delete(DailyAttendance).where(DailyAttendance.employee_id.in_(ids)))
        s.execute(delete(Employee).where(Employee.id.in_(ids)))


def _sheet(data: bytes):
    return openpyxl.load_workbook(io.BytesIO(data)).active


def test_cell_text_matches_the_sample_format():
    d = date(2026, 11, 2)
    assert davomat_xlsx.cell_text(_utc(d, 9, 9, 30), _utc(d, 18, 16, 40)) == \
        "K: 09:09\nC: 18:16\n🕒 9h 7m"
    # No check-out: unknown hours, not zero.
    assert davomat_xlsx.cell_text(_utc(d, 8, 42), None) == "K: 08:42\nC: -"
    assert davomat_xlsx.cell_text(None, _utc(d, 18, 0)) == "K: -\nC: 18:00"
    # A seen exit on a day that never closed is not the end of the day.
    assert davomat_xlsx.cell_text(_utc(d, 9, 0), _utc(d, 13, 0), closed=False) == \
        "K: 09:00\nC: 13:00?"


def test_grid_layout_and_roster(people):
    with session_scope() as s:
        ws = _sheet(davomat_xlsx.build(s, START, END, department="XLSX-TEST"))

    assert ws["A3"].value == "Davomat hisoboti — 2026-11-01 dan 2026-11-30 gacha"
    assert [ws.cell(5, c).value for c in (1, 2, 3)] == ["#", "Xodim ID", "To'liq ism"]
    assert ws["D5"].value == "01.11\nYa" and ws["E5"].value == "02.11\nDu"
    assert ws.cell(5, 3 + 30).value == "30.11\nDu"            # one column per day
    assert ws["D5"].fill.fgColor.rgb.endswith("FFDDBB")        # Sunday shaded
    assert ws["E5"].fill.fgColor.rgb.endswith("E2E8F0")
    assert ws.freeze_panes == "D6"

    # Sorted by name; the person with no attendance is still listed.
    assert [ws["B6"].value, ws["C6"].value] == ["GRID-1", "Aaa Grid Tester"]
    assert [ws["B7"].value, ws["C7"].value] == ["GRID-2", "Bbb Grid Absent"]
    assert ws["E6"].value == "K: 09:09\nC: 18:16\n🕒 9h 7m"
    assert ws["F6"].value == "K: 08:42\nC: -"
    assert ws["G6"].value == "K: 09:00\nC: 13:00?"            # no span on an unclosed day
    assert ws["H6"].value is None and ws["E7"].value is None
    assert ws["D6"].fill.fgColor.rgb.endswith("FFDDBB")


def test_every_signed_in_role_can_download(people):
    client = TestClient(app, follow_redirects=False)
    prefix = settings.url_prefix.rstrip("/")
    for role in ("admin", "operator", "viewer"):
        cookie = sign_session(user_id=1, username=role, is_admin=role == "admin", role=role)
        r = client.get(f"{prefix}/api/attendance/timesheet/xlsx",
                       params={"start_date": "2026-11-01", "end_date": "2026-11-30",
                               "department": "XLSX-TEST"},
                       headers={"Cookie": f"{COOKIE_NAME}={cookie}"})
        assert r.status_code == 200, role
        assert "davomat_hisoboti_2026-11-01_2026-11-30.xlsx" in r.headers["content-disposition"]
        assert _sheet(r.content)["C6"].value == "Aaa Grid Tester"
