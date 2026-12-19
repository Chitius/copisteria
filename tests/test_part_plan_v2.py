"""Focused tests for part_plan_v2: staff recovery, grouping, naming and gating."""
from __future__ import annotations

from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from copisteria import front, write
from copisteria.read import Reading
from copisteria.scorepipe_fixes import FIX_FLAGS, part_plan, staves_grid
from copisteria.scorepipe_fixes.geometry import synthetic_token

from .test_front_write import det, staff_row, _tokens


def _sym(i, cls, fam, box, p=0.99, staff=0, bar=0):
    return SimpleNamespace(
        i=i, cls=cls, fam=fam, box=list(box), p=p, staff=staff, bar=bar,
        cx=0.5 * (box[0] + box[2]), cy=0.5 * (box[1] + box[3]),
        attrs={}, attr_p={}, synthetic=False,
    )


def _staff(y0, y1, sp=10.0, x0=20.0, x1=380.0, bars=None, score=None):
    st = front.Staff(bars=list(bars or []), sp=sp, y0=y0, y1=y1, x0=x0, x1=x1)
    if score is not None:
        st._v2_score = score
    return st


def _real_tok(cls):
    return {"real": {"p": 1.0}, "cls": {"v": cls}}


def test_partial_line_fit_recovers_staff_with_a_missing_line_and_rejects_beam_stack():
    gray = np.full((320, 420), 246, dtype=np.uint8)
    # staff A has its fourth line missing; staff B is complete; x 30..390
    for y in (60, 70, 80, 100):
        gray[y:y + 2, 30:390] = 0
    for y in (160, 170, 180, 190, 200):
        gray[y:y + 2, 30:390] = 0
    # a thick beam stack just below staff B: close enough to look like lines, but thick
    gray[212:240, 120:300] = 0
    dets = [
        det("measure", (30, 60, 390, 100), 0.9),
        det("measure", (30, 160, 390, 200), 0.9),
        det("note_quarter", (100, 75, 110, 85), staff_position=0),
        det("note_quarter", (100, 175, 110, 185), staff_position=0),
    ]
    syms = front.merge(dets)
    staves = part_plan.ink_staves_v2(front, gray, syms)
    assert staves is not None
    assert len(staves) == 2
    assert abs(staves[0].y0 - 60) <= 2 and abs(staves[0].y1 - 100) <= 2
    assert abs(staves[1].y0 - 160) <= 2 and abs(staves[1].y1 - 200) <= 2


def test_clean_staves_drops_near_touching_and_symbol_free_phasm_staves():
    # two real staves with confident measure boxes; one near-touching phantom and one
    # beam "staff" without measure/musical support
    real0 = _staff(60, 100, score=5.0)
    real1 = _staff(180, 220, score=5.0)
    near = _staff(110, 150, score=1.0)          # 1 sp below real0
    beam = _staff(260, 300, score=0.0)          # 6 sp below real1, no symbol support
    syms = [
        _sym(0, "measure", "measure", (30, 60, 390, 100), p=0.95),
        _sym(1, "measure", "measure", (30, 180, 390, 220), p=0.95),
        _sym(2, "note_quarter", "note", (100, 75, 110, 85), p=0.9),
        _sym(3, "note_quarter", "note", (100, 195, 110, 205), p=0.9),
        _sym(4, "note_quarter", "note", (100, 130, 110, 140), p=0.9),
    ]
    out = part_plan.clean_staves_v2(front, [real0, near, real1, beam], syms, page_h=400)
    assert [round(st.y0) for st in out] == [60, 180]


def test_braced_pair_completion_restores_missing_piano_staff_in_3_staff_page():
    vocal = _staff(20, 60, sp=10.0)
    piano_top = _staff(120, 160, sp=10.0)
    syms = [
        # the brace spans the piano pair: y 120..240
        _sym(0, "grpSym_brace", "grpSym", (10, 120, 20, 240)),
        _sym(1, "measure", "measure", (50, 120, 300, 160), p=0.9),
        _sym(2, "measure", "measure", (50, 200, 300, 240), p=0.9),
        _sym(3, "note_quarter", "note", (100, 215, 110, 225), p=0.9),
    ]
    out = part_plan.complete_braced_v2(front, [vocal, piano_top], syms, page_h=300)
    assert len(out) == 3
    assert [round(st.y0) for st in out] == [20, 120, 200]
    assert [round(st.y1) for st in out] == [60, 160, 240]
    # without any symbol in the inferred band, it is not invented
    assert len(part_plan.complete_braced_v2(front, [vocal, piano_top], syms[:2], page_h=300)) == 2


def test_brace_and_bracket_spans_use_staff_body_overlap():
    # bracket box whose midpoint coverage misses the outer staves (quartet scan case)
    staves = [_staff(92.5, 117.5, sp=6.2, x0=40, x1=700),
              _staff(144.6, 168.6, sp=6.2, x0=40, x1=700),
              _staff(195.6, 220.5, sp=6.2, x0=40, x1=700),
              _staff(250.5, 275.0, sp=6.2, x0=40, x1=700)]
    bracket = _sym(0, "grpSym_bracket", "grpSym", (60, 113.0, 75, 251.7))
    layout = SimpleNamespace(syms=[bracket], staves=staves,
                             systems=[SimpleNamespace(staves=[0, 1, 2, 3])])
    tok = {0: _real_tok("grpSym_bracket")}
    rd = SimpleNamespace(layout=layout, tok=tok)
    assert part_plan.part_groups_v2(rd, [part_plan_plan(i) for i in range(4)]) == [(0, 3, "bracket")]
    # the legacy midpoint rule only covered the middle two parts
    FIX_FLAGS["part_plan_v2"] = False
    try:
        assert write._part_groups(rd, [part_plan_plan(i) for i in range(4)]) == [(1, 2, "bracket")]
    finally:
        FIX_FLAGS["part_plan_v2"] = True


def part_plan_plan(i):
    return SimpleNamespace(staves=[i])


def test_plan_groups_v2_handles_mismatched_brace_spans_and_duplicates():
    staves = [_staff(0, 30, sp=10, x0=20, x1=300),
              _staff(100, 130, sp=10, x0=20, x1=300),
              _staff(160, 190, sp=10, x0=20, x1=300)]
    # brace overlaps only part of staff 1 and all of staff 2 -> pair (1, 2);
    # a duplicate brace and a one-staff brace must not create extra groups
    b1 = _sym(0, "grpSym_brace", "grpSym", (10, 110, 18, 190))
    b2 = _sym(1, "grpSym_brace", "grpSym", (10, 105, 18, 190))
    b3 = _sym(2, "grpSym_brace", "grpSym", (10, 0, 18, 30))
    layout = SimpleNamespace(syms=[b1, b2, b3], staves=staves,
                             systems=[SimpleNamespace(staves=[0, 1, 2])])
    tok = {0: _real_tok("grpSym_brace"), 1: _real_tok("grpSym_brace"),
           2: _real_tok("grpSym_brace")}
    rd = SimpleNamespace(layout=layout, tok=tok)
    assert part_plan.plan_groups_v2(rd) == [[0], [1, 2]]


def test_recover_missing_braces_v2_inside_3_staff_system():
    staves = [
        front.Staff(bars=[], sp=10.0, y0=20, y1=60, x0=40, x1=500),      # voice G2
        front.Staff(bars=[], sp=10.0, y0=120, y1=160, x0=40, x1=500),    # piano top G2
        front.Staff(bars=[], sp=10.0, y0=200, y1=240, x0=40, x1=500),    # piano bottom F4
    ]
    bars = []
    tok = {}
    for k, clef in enumerate(("G2", "G2", "F4")):
        tok[k] = {"real": {"p": 1.0}, "cls": {"v": "measure"},
                  "clef": {"v": clef}, "key": {"v": 0}, "time": {"v": "4/4"}}
        staves[k].bars = [k]
        bars.append(_sym(k, "measure", "measure", (40, staves[k].y0, 500, staves[k].y1), staff=k))
    # a detected barline through the piano pair only (not across the voice gap)
    bar = _sym(10, "barLine_single", "barLine", (300, 120, 304, 240))
    bars.append(bar)
    layout = SimpleNamespace(syms=bars, staves=staves,
                             systems=[SimpleNamespace(staves=[0, 1, 2], columns=[[0], [0], [0]])])
    rd = Reading(layout=layout, tok=tok)
    page = np.full((300, 560), 255, dtype=np.uint8)
    page[161:200, 298:306] = 0          # ink bridges the piano pair's gap only
    assert part_plan.recover_missing_braces_v2(rd, page) == 1
    braces = [s for s in layout.syms if getattr(s, "cls", "") == "grpSym_brace"]
    assert len(braces) == 1
    brace = braces[0]
    assert brace.fam == "grpSym" and brace.staff == 1
    assert brace.box[1] == 120 and brace.box[3] == 240
    assert tok[brace.i] == synthetic_token("grpSym_brace")
    assert part_plan.recover_missing_braces_v2(rd, page) == 0


def test_unlabelled_braced_grand_staff_stays_neutral(monkeypatch):
    from copisteria import links
    monkeypatch.setattr(links, "load", lambda: None)
    dets = staff_row(100, [0, 150, 300]) + staff_row(220, [0, 150, 300]) + [
        det("grpSym_brace", (10, 100, 18, 260)),
        det("note_quarter", (50, 115, 60, 125), staff_position=0),
    ]
    L = front.build(dets, 400, 360)
    root_xml = write.write(Reading(layout=L, tok=_tokens(L)))
    root = ET.fromstring(root_xml.split("\n", 2)[2])
    assert [e.text for e in root.iter("part-name")] == ["Part 1"]
    FIX_FLAGS["part_plan_v2"] = False
    try:
        root_off = ET.fromstring(write.write(Reading(layout=L, tok=_tokens(L))).split("\n", 2)[2])
        assert [e.text for e in root_off.iter("part-name")] == ["Part 1"]
    finally:
        FIX_FLAGS["part_plan_v2"] = True


def test_part_plan_v2_flag_off_paths_are_not_called(monkeypatch):
    # front ink path: the v2 selector is bypassed when the flag is off
    monkeypatch.setitem(FIX_FLAGS, "part_plan_v2", False)
    called = []
    monkeypatch.setattr(part_plan, "choose_staves_v2", lambda *a, **k: called.append(1))
    gray = np.full((200, 320), 255, dtype=np.uint8)
    for y in (60, 70, 80, 90, 100):
        gray[y, 30:290] = 0
    syms = front.merge(staff_row(60, [30, 150, 290], sp=10.0))
    front._ink_staves(gray, syms)
    assert called == []
    # writer: the v2 brace-recovery hook is bypassed when the flag is off
    from copisteria import links
    monkeypatch.setattr(links, "load", lambda: None)
    dets = staff_row(100, [0, 150, 300]) + staff_row(220, [0, 150, 300]) + [
        det("grpSym_brace", (10, 100, 18, 260)),
        det("note_quarter", (50, 115, 60, 125), staff_position=0),
    ]
    L = front.build(dets, 400, 360)
    monkeypatch.setitem(FIX_FLAGS, "grand_staff_brace_recovery", False)
    monkeypatch.setattr(part_plan, "recover_missing_braces_v2", lambda *a, **k: called.append(2))
    write.write(Reading(layout=L, tok=_tokens(L)))
    assert called == []


def test_three_staff_organ_brace_is_one_part_with_zero_defects():
    staves = [_staff(0, 40), _staff(100, 140), _staff(200, 240)]
    brace = _sym(0, "grpSym_brace", "grpSym", (10, 0, 18, 240))
    layout = SimpleNamespace(syms=[brace], staves=staves,
                             systems=[SimpleNamespace(staves=[0, 1, 2], columns=[[0], [0], [0]])])
    rd = SimpleNamespace(layout=layout, tok={0: _real_tok("grpSym_brace")})
    assert part_plan.structural_defects(staves, [brace]) == 0
    assert part_plan.plan_groups_v2(rd) == [[0, 1, 2]]
    assert part_plan.braced_pairs_in_system(layout, layout.systems[0], [brace]) == {0, 1}
    assert write._plan_parts(rd) == [write.PartPlan(staves=[0, 1, 2])]


def test_restore_dropped_staves_silent_staff_survives_part_plan_v2(monkeypatch):
    printed = [
        SimpleNamespace(top=0.0, bottom=40.0, x0=0.0, x1=300.0, spacing=10.0, mid=20.0),
        SimpleNamespace(top=100.0, bottom=140.0, x0=0.0, x1=300.0, spacing=10.0, mid=120.0),
        SimpleNamespace(top=200.0, bottom=240.0, x0=0.0, x1=300.0, spacing=10.0, mid=220.0),
    ]
    kept = [
        front.Staff(bars=[], sp=10.0, y0=0, y1=40, x0=0, x1=300),
        front.Staff(bars=[], sp=10.0, y0=200, y1=240, x0=0, x1=300),
    ]
    monkeypatch.setattr(staves_grid, "_line_staves", lambda _page: printed)
    staves = staves_grid.restore_dropped_staves(front, None, kept)
    assert [round(st.y0) for st in staves] == [0, 100, 200]
    restored = staves[1]
    assert not hasattr(restored, "_v2_score")
    syms = [
        _sym(0, "measure", "measure", (0, 0, 300, 40), p=0.9),
        _sym(1, "measure", "measure", (0, 200, 300, 240), p=0.9),
        _sym(2, "note_quarter", "note", (100, 15, 110, 25), p=0.9),
    ]
    # a fitted phantom with no support is dropped, while the restored silent staff (no _v2_score) stays
    phantom = _staff(150, 190, score=0.0)
    out = part_plan.clean_staves_v2(front, [*staves, phantom], syms, page_h=300)
    assert any(st is restored for st in out)
    assert all(st is not phantom for st in out)


def test_bracket_does_not_block_missing_keyboard_brace_and_clefs_carry():
    # two systems: the second prints no clef on its bar heads, but inherits G above F from the first
    staves = [
        front.Staff(bars=[0], sp=10.0, y0=20, y1=60, x0=40, x1=500),
        front.Staff(bars=[1], sp=10.0, y0=100, y1=140, x0=40, x1=500),
        front.Staff(bars=[2], sp=10.0, y0=220, y1=260, x0=40, x1=500),
        front.Staff(bars=[3], sp=10.0, y0=300, y1=340, x0=40, x1=500),
    ]
    tok = {
        0: {"real": {"p": 1.0}, "cls": {"v": "measure"}, "clef": {"v": "G2"}},
        1: {"real": {"p": 1.0}, "cls": {"v": "measure"}, "clef": {"v": "F4"}},
        2: {"real": {"p": 1.0}, "cls": {"v": "measure"}, "clef": {"v": None}},
        3: {"real": {"p": 1.0}, "cls": {"v": "measure"}, "clef": {"v": None}},
    }
    syms = [
        _sym(0, "measure", "measure", (40, 20, 500, 60), staff=0),
        _sym(1, "measure", "measure", (40, 100, 500, 140), staff=1),
        _sym(2, "measure", "measure", (40, 220, 500, 260), staff=2),
        _sym(3, "measure", "measure", (40, 300, 500, 340), staff=3),
        _sym(4, "grpSym_bracket", "grpSym", (10, 212, 20, 348)),
        _sym(5, "barLine_single", "barLine", (298, 220, 302, 340)),
    ]
    tok[4] = _real_tok("grpSym_bracket")
    layout = SimpleNamespace(syms=syms, staves=staves,
                             systems=[SimpleNamespace(staves=[0, 1], columns=[[0], [0]]),
                                      SimpleNamespace(staves=[2, 3], columns=[[0], [0]])])
    rd = Reading(layout=layout, tok=tok)
    page = np.full((400, 560), 255, dtype=np.uint8)
    page[261:300, 298:303] = 0
    # continuation system with inherited G/F gets its brace despite the bracket spanning the pair
    assert part_plan.recover_missing_braces_v2(rd, page) == 1
    braces = [s for s in layout.syms if getattr(s, "cls", "") == "grpSym_brace"]
    assert len(braces) == 1
    assert braces[0].box[1] == 220 and braces[0].box[3] == 340


def test_complete_braced_v2_does_not_fabricate_middle_staff_in_wide_piano_grand_staff():
    # Two staves separated by 8*sp inside a brace, with a symbol in the middle gap.
    staves = [_staff(20, 60, sp=10.0), _staff(140, 180, sp=10.0)]
    syms = [
        _sym(0, "grpSym_brace", "grpSym", (10, 20, 18, 180)),
        _sym(1, "note_quarter", "note", (100, 95, 110, 105), p=0.9),
    ]
    out = part_plan.complete_braced_v2(front, staves, syms, page_h=300)
    assert len(out) == 2
    assert [round(st.y0) for st in out] == [20, 140]
