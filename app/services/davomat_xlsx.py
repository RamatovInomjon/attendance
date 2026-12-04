"""The monthly attendance grid ("Davomat hisoboti") as an Excel workbook.

One row per employee, one column per day, each cell "K: <first in> /
C: <last out> / 🕒 <out - in>" - the layout HR already receives from the
faceid.airi.uz system (sample: davomat_hisoboti_2026-11-01_2026-11-30.xlsx),
so the two can be read side by side.

Two choices differ from the Tabel CSV on purpose, because the grid answers a
different question ("when was each person here, day by day"):

* The roster is EVERY active employee, plus anyone inactive who has a row in
  the range. An empty row is the point of a grid - it shows who did not come -
  whereas the Tabel list only reports what was measured.
* The clock line is the span from first check-in to last check-out, exactly
  what the two times above it say - but only on a CLOSED day. A day with no
  check-out shows "C: -", and a day that never closed after a seen exit (out
  for lunch, back in, final departure missed) shows that exit as "C: 13:00?"
  with no span: "last OUT wins", so the time is real, but it is not the end of
  the day, and printing "4h" for it would state hours nobody measured - see
  app/services/timesheet.py.
"""
from __future__ import annotations

import io
from datetime import date, timedelta
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sqlalchemy import or_, select

from app.config import settings
from app.db.models import DailyAttendance, Employee, PresenceStatus
from app.services.timesheet import INCOMPLETE_STATUSES, _employee_filter

LOGO = Path(__file__).resolve().parents[2] / "static" / "images" / "airi-logo.png"
WEEKDAYS = ("Du", "Se", "Ch", "Pa", "Ju", "Sh", "Ya")   # Monday first, as date.weekday()

_HEADER_FILL = PatternFill("solid", fgColor="E2E8F0")
_WEEKEND_FILL = PatternFill("solid", fgColor="FFDDBB")
_THIN = Side(style="thin")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
FIRST_DAY_COL = 4                                        # A=#, B=ID, C=name
HEADER_ROW = 5


def _hm(dt) -> str:
    return dt.astimezone(settings.tz).strftime("%H:%M") if dt else "-"


def cell_text(check_in, check_out, closed: bool = True) -> str:
    """'K: 09:09\\nC: 18:16\\n🕒 9h 7m'; the clock line only on a closed day."""
    if not closed and check_out:
        return f"K: {_hm(check_in)}\nC: {_hm(check_out)}?"
    text = f"K: {_hm(check_in)}\nC: {_hm(check_out)}"
    if closed and check_in and check_out and check_out >= check_in:
        minutes = int((check_out - check_in).total_seconds()) // 60
        text += f"\n🕒 {minutes // 60}h {minutes % 60}m"
    return text


def rows(s, start: date, end: date, *, query: str | None = None,
         department: str | None = None) -> list[tuple[Employee, dict]]:
    """[(employee, {business_date: DailyAttendance})], sorted by full name."""
    seen_in_range = select(DailyAttendance.employee_id).where(
        DailyAttendance.business_date.between(start, end))
    people = s.execute(_employee_filter(
        select(Employee).where(or_(Employee.is_active.is_(True),
                                   Employee.id.in_(seen_in_range))),
        query, department,
    )).scalars().all()
    by_person: dict[int, dict] = {e.id: {} for e in people}
    if by_person:
        for d in s.execute(select(DailyAttendance).where(
                DailyAttendance.business_date.between(start, end),
                DailyAttendance.employee_id.in_(list(by_person)))).scalars():
            by_person[d.employee_id][d.business_date] = d
    people = sorted(people, key=lambda e: (e.full_name or "").casefold())
    return [(e, by_person[e.id]) for e in people]


def build(s, start: date, end: date, *, query: str | None = None,
          department: str | None = None) -> bytes:
    days = [start + timedelta(n) for n in range((end - start).days + 1)]
    last_col = FIRST_DAY_COL + len(days) - 1
    wb = Workbook()
    ws = wb.active
    ws.title = "Oylik Hisobot"

    ws.merge_cells(start_row=1, start_column=1, end_row=2, end_column=5)
    ws.row_dimensions[1].height = ws.row_dimensions[2].height = 30
    if LOGO.exists():
        from openpyxl.drawing.image import Image
        logo = Image(str(LOGO))
        logo.width, logo.height = round(76 * logo.width / logo.height), 76
        ws.add_image(logo, "A1")

    ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=last_col)
    title = ws.cell(row=3, column=1,
                    value=f"Davomat hisoboti — {start.isoformat()} dan {end.isoformat()} gacha")
    title.font = Font(size=14, bold=True)
    title.alignment = _CENTER
    ws.row_dimensions[3].height = 30

    header = ["#", "Xodim ID", "To'liq ism"] + [
        f"{d:%d.%m}\n{WEEKDAYS[d.weekday()]}" for d in days]
    for col, value in enumerate(header, 1):
        c = ws.cell(row=HEADER_ROW, column=col, value=value)
        c.font = Font(size=10, bold=True)
        c.alignment, c.border = _CENTER, _BORDER
        weekend = col >= FIRST_DAY_COL and days[col - FIRST_DAY_COL].weekday() >= 5
        c.fill = _WEEKEND_FILL if weekend else _HEADER_FILL
    ws.row_dimensions[HEADER_ROW].height = 30

    for i, (emp, by_day) in enumerate(rows(s, start, end, query=query,
                                           department=department), 1):
        r = HEADER_ROW + i
        for col, value in ((1, i), (2, emp.external_id or ""), (3, emp.full_name)):
            c = ws.cell(row=r, column=col, value=value)
            c.alignment, c.border = (_LEFT if col == 3 else _CENTER), _BORDER
        for j, d in enumerate(days):
            att = by_day.get(d)
            c = ws.cell(row=r, column=FIRST_DAY_COL + j,
                        value=cell_text(att.check_in_time, att.check_out_time,
                                        closed=not (att.status in INCOMPLETE_STATUSES
                                                    or att.presence == PresenceStatus.INSIDE))
                        if att and (att.check_in_time or att.check_out_time) else None)
            c.alignment, c.border = _CENTER, _BORDER
            if d.weekday() >= 5:
                c.fill = _WEEKEND_FILL
        ws.row_dimensions[r].height = 45

    ws.column_dimensions["B"].width = 15
    ws.column_dimensions["C"].width = 30
    for col in range(FIRST_DAY_COL, last_col + 1):
        ws.column_dimensions[get_column_letter(col)].width = 12
    ws.freeze_panes = ws.cell(row=HEADER_ROW + 1, column=FIRST_DAY_COL)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
