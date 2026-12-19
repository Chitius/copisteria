"""Keep a system's silent staves and recover a missed grand-staff brace.

``restore_dropped_staves`` puts back the staves the front end's ink filter removed, and only
when the page's own grid says they belong: matching line spacing, horizontal extent, staff
gap and a place inside the kept staff block, never overlapping an already-kept staff.

``recover_missing_grand_staff_braces`` is a compatibility delegate to the unified
``part_plan.recover_missing_braces_v2`` (including 3+ staff systems and continuation clefs).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

#: A restored staff's line spacing against the page's, the same window ``_ink_staves_from`` uses.
SPACE_RATIO = (0.6, 1.6)
#: How far a restored staff's line ends may sit from its neighbour's, in staff spaces.
EXTENT_SPACES = 1.5
#: Distance to the nearest kept staff, in page staff gaps.
GAP_RATIO = (0.5, 1.5)
#: How far outside the kept block a staff may still belong to the page, in staff gaps.
EDGE_GAPS = 1.5
#: Below this many kept staves there is no grid to check a candidate against.
MIN_KEPT = 2


@dataclass(frozen=True)
class StaffLine:
    """One printed staff: its line block in page pixels, from either staff source."""

    top: float
    bottom: float
    x0: float
    x1: float
    spacing: float

    @property
    def mid(self) -> float:
        return 0.5 * (self.top + self.bottom)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    count = len(ordered)
    if not count:
        return 0.0
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def plan_grid_staves(
    kept: list[StaffLine],
    printed: list[StaffLine],
    *,
    space_ratio: tuple[float, float] = SPACE_RATIO,
    gap_ratio: tuple[float, float] = GAP_RATIO,
) -> list[StaffLine]:
    """The printed staves that belong to the page's staff grid but are missing from ``kept``.

    Order follows ``printed``.  A staff is only returned when the kept staves describe a grid
    the candidate fits; with fewer than two kept staves there is nothing to compare against,
    so nothing is returned.
    """
    if len(kept) < MIN_KEPT or not printed:
        return []
    space = _median([staff.spacing for staff in kept])
    if space <= 0:
        return []
    kept_mids = sorted(staff.mid for staff in kept)
    gaps = [later - earlier for earlier, later in zip(kept_mids, kept_mids[1:])]
    gap = _median(gaps)
    if gap <= 0:
        return []

    restored: list[StaffLine] = []
    for staff in sorted(printed, key=lambda line: line.mid):
        if not space_ratio[0] * space <= staff.spacing <= space_ratio[1] * space:
            continue
        neighbour = min(kept, key=lambda other: abs(other.mid - staff.mid))
        if abs(staff.mid - neighbour.mid) < 0.5 * space:
            continue  # the same staff, already kept
        if (
            abs(staff.x0 - neighbour.x0) > EXTENT_SPACES * space
            or abs(staff.x1 - neighbour.x1) > EXTENT_SPACES * space
        ):
            continue  # a page border, a rule or a scratch: different horizontal extent
        if staff.mid < kept_mids[0] - EDGE_GAPS * gap or staff.mid > kept_mids[-1] + EDGE_GAPS * gap:
            continue  # outside the page's staff block
        distance = min(abs(staff.mid - mid) for mid in kept_mids)
        if not gap_ratio[0] * gap <= distance <= gap_ratio[1] * gap:
            continue  # too close to be a staff of its own, or too far to belong to this page
        if any(
            staff.top <= other.bottom and staff.bottom >= other.top
            for other in kept
        ):
            continue  # overlaps an already-kept staff
        if any(
            abs(staff.mid - other.mid) < 0.5 * space
            or (staff.top <= other.bottom and staff.bottom >= other.top)
            for other in restored
        ):
            continue
        restored.append(staff)
    return restored


def _line_staves(page) -> list[StaffLine]:
    """Every staff the line finder sees on ``page`` (a greyscale array)."""
    from PIL import Image

    from copisteria.vision.page.staves import find_staves

    found = find_staves(Image.fromarray(page))
    return [
        StaffLine(
            float(staff.top),
            float(staff.bottom),
            float(staff.x0),
            float(staff.x1),
            float(staff.spacing),
        )
        for staff in found.staves
    ]


def _kept_lines(kept) -> list[StaffLine]:
    """The front end's staves, read as the same line block."""
    return [
        StaffLine(float(staff.y0), float(staff.y1), float(staff.x0), float(staff.x1), float(staff.sp))
        for staff in kept
    ]


def restore_dropped_staves(front, page, kept):
    """``kept`` plus the printed staves the ink filter removed, in top-to-bottom order.

    A page the line finder cannot read again keeps the front end's staves unchanged: a hook
    must never cost a page its layout.
    """
    if not kept:
        return kept
    try:
        missing = plan_grid_staves(_kept_lines(kept), _line_staves(page))
    except Exception as exc:
        print(f"warning: staff hook skipped this page ({exc})", file=sys.stderr)
        return kept
    if not missing:
        return kept
    restored = list(kept)
    for line in missing:
        restored.append(
            front.Staff(
                bars=[],
                sp=max(1.0, line.spacing),
                y0=line.top,
                y1=line.bottom,
                x0=line.x0,
                x1=line.x1,
            )
        )
    restored.sort(key=lambda staff: staff.mid)
    return restored


class _SyntheticSymbol:
    """Minimal symbol node compatible with ``copisteria.front.Sym`` and the writer."""

    def __init__(
        self,
        *,
        i: int,
        cls: str,
        fam: str,
        staff: int,
        bar: int,
        box: tuple[float, float, float, float],
        p: float = 0.99,
    ) -> None:
        self.i = i
        self.cls = cls
        self.fam = fam
        self.staff = staff
        self.bar = bar
        self.box = box
        self.cx = 0.5 * (box[0] + box[2])
        self.cy = 0.5 * (box[1] + box[3])
        self.p = p
        self.attrs: dict[str, str] = {}
        self.attr_p: dict[str, float] = {}
        self.attr_dist: dict[str, float] = {}
        self.post: dict = {}
        self.n = 1
        self.synthetic = False
        self.det = -1
        self.cand = False


def recover_missing_grand_staff_braces(rd, image=None) -> int:
    """Compatibility delegate to the unified :func:`part_plan.recover_missing_braces_v2`."""
    from .part_plan import recover_missing_braces_v2

    return recover_missing_braces_v2(rd, image)


__all__ = [
    "EDGE_GAPS",
    "EXTENT_SPACES",
    "GAP_RATIO",
    "MIN_KEPT",
    "SPACE_RATIO",
    "StaffLine",
    "plan_grid_staves",
    "recover_missing_grand_staff_braces",
    "restore_dropped_staves",
]
