"""Unit and wiring tests for the general scorepipe OMR fixes ported into copisteria."""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from copisteria import FORK_FEATURES, front, read, revise, write
from copisteria.read import Reading
from copisteria.scorepipe_fixes import (
    FIX_FLAGS,
    enabled,
    fixes_disabled,
)
from copisteria.scorepipe_fixes import assign, fast_runs, geometry, staves_grid, tremolos, triplets


def _make_sym(
    idx: int,
    cls: str,
    fam: str,
    box: list[float],
    *,
    staff: int = 0,
    bar: int = 0,
    attrs: dict | None = None,
    attr_p: dict | None = None,
    synthetic: bool = False,
):
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    return SimpleNamespace(
        i=idx,
        cls=cls,
        fam=fam,
        box=list(box),
        cx=cx,
        cy=cy,
        staff=staff,
        bar=bar,
        attrs=dict(attrs or {}),
        attr_p=dict(attr_p or {}),
        synthetic=synthetic,
    )


def _real_tok(cls):
    return {"real": {"p": 1.0}, "cls": {"v": cls}}


def _draw_beam_and_stems(
    width: int,
    height: int,
    beam_box: tuple[int, int, int, int],
    n_bars: int,
    note_boxes: list[tuple[int, int, int, int]],
    *,
    bar_thick: int = 4,
    bar_gap: int = 4,
) -> np.ndarray:
    gray = np.full((height, width), 255, dtype=np.uint8)
    bx0, by0, bx1, by1 = beam_box
    for b_idx in range(n_bars):
        y = by0 + b_idx * (bar_thick + bar_gap)
        gray[y : min(by1, y + bar_thick), bx0:bx1] = 0
    beam_top = by0
    beam_bot = min(by1, by0 + n_bars * (bar_thick + bar_gap) - bar_gap)
    for nx0, ny0, nx1, ny1 in note_boxes:
        gray[ny0:ny1, nx0:nx1] = 0
        ncx = (nx0 + nx1) // 2
        ncy = (ny0 + ny1) // 2
        if ncy > beam_bot:
            gray[beam_bot:ny0, ncx : ncx + 2] = 0
        elif ncy < beam_top:
            gray[ny1:beam_top, ncx : ncx + 2] = 0
    return gray


def test_fork_features_lists_all_wired_groups():
    assert isinstance(FORK_FEATURES, frozenset)
    assert FORK_FEATURES == frozenset({
        "non_overlapping_staves",
        "ink_staves_coverage_guard",
        "restore_dropped_staves",
        "grand_staff_brace_recovery",
        "mid_bar_clef_state",
        "cross_voice_spanners",
        "assign_inside_staff",
        "assign_ottava_staff",
        "tremolos",
        "chop_preserve_spanners",
        "octave_clamp",
        "octave_pedal_guard",
        "expression_dash_octave_guard",
        "dedupe_spanners",
        "classical_pedal_pairing",
        "outlier_pitch_guard",
        "shared_noteheads",
        "measure_neighbor_peaks",
        "part_plan_v2",
        "barline_revision_v2",
        "joint_rhythm_dp",
    })
    assert {k for k, v in FIX_FLAGS.items() if v} <= FORK_FEATURES
    assert not any(FIX_FLAGS[k] for k in ("inside_staff_positions", "fast_runs", "triplets"))


def test_fix_flags_and_env_kill_switch(monkeypatch):
    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES", raising=False)
    monkeypatch.delenv("COPISTERIA_ENABLE_FORK_FIXES", raising=False)
    assert not fixes_disabled()
    assert enabled("restore_dropped_staves") and enabled("outlier_pitch_guard")
    assert not enabled("fast_runs") and not enabled("triplets") and not enabled("inside_staff_positions")
    monkeypatch.setenv("COPISTERIA_ENABLE_FORK_FIXES", "fast_runs, triplets ; unknown_flag")
    assert enabled("fast_runs") and enabled("triplets")
    assert not enabled("inside_staff_positions") and not enabled("unknown_flag")
    monkeypatch.setenv("COPISTERIA_DISABLE_FORK_FIXES", "1")
    assert fixes_disabled()
    assert not enabled("restore_dropped_staves")
    assert not enabled("fast_runs") and not enabled("triplets")
    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES")
    monkeypatch.delenv("COPISTERIA_ENABLE_FORK_FIXES")
    monkeypatch.setitem(FIX_FLAGS, "restore_dropped_staves", False)
    assert not enabled("restore_dropped_staves")
    assert enabled("tremolos")


def test_geometry_helpers():
    assert geometry.parse_meter_beats("4/4") == 4.0
    assert geometry.parse_meter_beats("6/8") == 3.0
    assert geometry.parse_meter_beats("invalid", default=2.0) == 2.0
    assert geometry.clef_step_offset("F4", "G2") == -12
    assert geometry.synthetic_token("grpSym_brace") == {
        "real": {"v": 1, "det": 1, "p": 0.99},
        "cls": {"v": "grpSym_brace", "det": "grpSym_brace", "p": 0.99},
    }
    gray = _draw_beam_and_stems(200, 120, (20, 30, 180, 62), n_bars=3, note_boxes=[])
    assert geometry.count_beam_bars(gray, [20, 30, 180, 62], sp=16.0) == 3
    # Tinted scan still reads 3 beam bars and hollow heads.
    tinted = np.full((140, 200), 195, dtype=np.uint8)
    for b_idx in range(3):
        y = 30 + b_idx * 8
        tinted[y : y + 4, 20:180] = 60
    assert geometry.count_beam_bars(tinted, [20, 30, 180, 62], sp=16.0) == 3
    tinted[80:96, 50:68] = 60
    tinted[83:93, 53:65] = 190
    assert geometry.is_hollow_notehead(tinted, [50, 80, 68, 96])


def test_assign_inside_staff_and_ottava():
    bar0 = _make_sym(0, "measure", "measure", [0, 100, 400, 164], staff=0)
    bar1 = _make_sym(1, "measure", "measure", [0, 260, 400, 324], staff=1)
    hijacked = _make_sym(
        2,
        "note_16th",
        "note",
        [120, 118, 134, 132],
        staff=1,
        attrs={"staff_position": "19"},
        attr_p={"staff_position": 0.51},
    )
    normal = _make_sym(
        3, "note_16th", "note", [160, 280, 174, 294], staff=1,
        attrs={"staff_position": "0"}, attr_p={"staff_position": 0.99},
    )
    staves = [
        SimpleNamespace(bars=[0], y0=100.0, y1=164.0, sp=16.0),
        SimpleNamespace(bars=[1], y0=260.0, y1=324.0, sp=16.0),
    ]
    syms = [bar0, bar1, hijacked, normal]
    assert assign.fix_inside_staff_assignments(syms, staves, geometry.staff_band) == 1
    assert (hijacked.staff, hijacked.bar) == (0, 0)
    assert hijacked.attrs["staff_position"] == "<na>"
    assert "staff_position" not in hijacked.attr_p
    assert normal.staff == 1

    misplaced_8va = _make_sym(4, "octave_8a", "octave", [120, 200, 300, 215], staff=0)
    misplaced_8vb = _make_sym(5, "octave_8b", "octave", [320, 200, 380, 215], staff=1)
    placed = _make_sym(6, "octave_8a", "octave", [40, 70, 120, 82], staff=0)
    generic = _make_sym(7, "octave_8", "octave", [160, 200, 240, 215], staff=0)
    all_syms = [bar0, bar1, misplaced_8va, misplaced_8vb, placed, generic]
    assert assign.fix_ottava_staff_assignments(all_syms, staves, geometry.staff_band) == 2
    assert (misplaced_8va.staff, misplaced_8va.bar) == (1, 0)
    assert (misplaced_8vb.staff, misplaced_8vb.bar) == (0, 0)
    assert (placed.staff, placed.bar) == (0, 0)
    assert (generic.staff, generic.bar) == (0, 0)


def test_assign_positions_and_front_wiring(monkeypatch):
    bar0 = _make_sym(0, "measure", "measure", [0, 100, 400, 164], staff=0)
    outlier = _make_sym(1, "note_eighth", "note", [100, 118, 114, 130], staff=0)
    normal = _make_sym(2, "note_eighth", "note", [140, 126, 154, 138], staff=0)
    layout = SimpleNamespace(
        syms=[bar0, outlier, normal],
        staves=[SimpleNamespace(bars=[0], y0=100.0, y1=164.0, sp=16.0)],
        systems=[SimpleNamespace(staves=[0])],
    )
    tok = {1: {"pos": {"v": -24, "p": 0.65}}, 2: {"pos": {"v": 0, "p": 0.99}}}
    rd = SimpleNamespace(layout=layout, tok=tok)
    assert assign.fix_inside_staff_positions(rd) == 1
    assert tok[1]["pos"]["v"] == 1 and tok[2]["pos"]["v"] == 0

    # front._assign wiring restores a note hijacked by a distant staff; env kill switch skips it.
    def fixture():
        b0 = _make_sym(0, "measure", "measure", [0, 100, 400, 164])
        b1 = _make_sym(1, "measure", "measure", [0, 260, 400, 324])
        n = _make_sym(
            2, "note_16th", "note", [120, 118, 134, 132], staff=-1,
            attrs={"staff_position": "19"}, attr_p={"staff_position": 0.51},
        )
        st = [
            SimpleNamespace(bars=[0], y0=100.0, y1=164.0, sp=16.0, x0=0.0, x1=400.0, mid=132.0),
            SimpleNamespace(bars=[1], y0=260.0, y1=324.0, sp=16.0, x0=0.0, x1=400.0, mid=292.0),
        ]
        return [b0, b1, n], st, n

    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES", raising=False)
    syms, staves, note = fixture()
    front._assign(syms, staves)
    assert (note.staff, note.bar) == (0, 0)
    assert note.attrs["staff_position"] == "<na>"

    monkeypatch.setenv("COPISTERIA_DISABLE_FORK_FIXES", "1")
    syms, staves, note = fixture()
    front._assign(syms, staves)
    assert (note.staff, note.bar) == (1, 0)
    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES")


def test_revise_applies_reading_hooks_and_honors_disable(monkeypatch):
    bar0 = _make_sym(0, "measure", "measure", [0, 100, 400, 164], staff=0)
    outlier = _make_sym(1, "note_eighth", "note", [100, 118, 114, 130], staff=0)
    layout = SimpleNamespace(
        syms=[bar0, outlier],
        staves=[SimpleNamespace(bars=[0], y0=100.0, y1=164.0, sp=16.0)],
        systems=[SimpleNamespace(staves=[0])],
    )
    tok = {1: {"pos": {"v": -24, "p": 0.65}}}
    rd = SimpleNamespace(layout=layout, tok=tok)
    monkeypatch.setattr(revise, "missed_bar_lines", lambda _rd, _image: {})
    monkeypatch.setattr(read, "read", lambda *args, **kwargs: rd)
    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES", raising=False)
    monkeypatch.setitem(FIX_FLAGS, "inside_staff_positions", True)
    assert revise.read_revised([], 300, 300, model=None) is rd
    assert tok[1]["pos"]["v"] == 1

    tok[1]["pos"] = {"v": -24, "p": 0.65}
    monkeypatch.setenv("COPISTERIA_DISABLE_FORK_FIXES", "1")
    assert revise.read_revised([], 300, 300, model=None) is rd
    assert tok[1]["pos"]["v"] == -24
    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES")


def _grid(count: int = 8, *, top: float = 300.0, step: float = 300.0, height: float = 80.0):
    return [
        staves_grid.StaffLine(
            top + index * step, top + index * step + height, 100.0, 2200.0, 20.0
        )
        for index in range(count)
    ]


def test_plan_grid_staves_restores_and_rejects_bad_candidates():
    printed = _grid()
    kept = [line for index, line in enumerate(printed) if index not in (0, 6)]
    assert [line.mid for line in staves_grid.plan_grid_staves(kept, printed)] == [
        printed[0].mid, printed[6].mid
    ]
    assert staves_grid.plan_grid_staves(printed, printed) == []
    assert staves_grid.plan_grid_staves([printed[3]], printed) == []
    border = staves_grid.StaffLine(-260.0, -180.0, 20.0, 2280.0, 20.0)
    assert staves_grid.plan_grid_staves(printed, printed + [border]) == []
    scratch = staves_grid.StaffLine(-260.0, -180.0, 100.0, 2200.0, 8.0)
    assert staves_grid.plan_grid_staves(printed, printed + [scratch]) == []
    smudge = staves_grid.StaffLine(560.0, 640.0, 100.0, 2200.0, 20.0)
    assert staves_grid.plan_grid_staves(printed, printed + [smudge]) == []
    overlap = staves_grid.StaffLine(printed[2].top + 60.0, printed[2].bottom + 60.0, 100.0, 2200.0, 20.0)
    assert staves_grid.plan_grid_staves(printed, printed + [overlap]) == []


def test_restore_dropped_staves_keeps_vertical_order_and_non_overlap(monkeypatch):
    printed = _grid(4)

    def Staff(**kwargs):  # noqa: N802 - mirrors front.Staff
        kwargs.setdefault("bars", [])
        staff = SimpleNamespace(**kwargs)
        staff.mid = 0.5 * (staff.y0 + staff.y1)
        return staff

    fake_front = SimpleNamespace(Staff=Staff)
    kept = [
        Staff(bars=[], sp=line.spacing, y0=line.top, y1=line.bottom, x0=line.x0, x1=line.x1)
        for line in printed
        if line is not printed[1]
    ]
    monkeypatch.setattr(staves_grid, "_line_staves", lambda _page: printed)
    restored = staves_grid.restore_dropped_staves(fake_front, page=None, kept=kept)
    assert [round(staff.y0, 3) for staff in restored] == [line.top for line in printed]
    assert all(staff.bars == [] for staff in restored)
    monkeypatch.setattr(staves_grid, "_line_staves", lambda _page: printed)
    assert staves_grid.restore_dropped_staves(fake_front, page=None, kept=kept[:3])
    monkeypatch.setattr(
        staves_grid, "_line_staves", lambda _page: (_ for _ in ()).throw(RuntimeError("bad"))
    )
    assert staves_grid.restore_dropped_staves(fake_front, page=None, kept=kept) is kept


def test_front_ink_staves_restores_silent_staff_without_overlap(monkeypatch):
    from copisteria.vision.page import staves as stave_mod
    from copisteria.vision.page.staves import Line, Staff, StaffMap

    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES", raising=False)
    dets = []
    for y in (100, 300):
        dets += [
            {"cls": "measure", "conf": 0.9, "xyxy": [0, y, 150, y + 40]},
            {"cls": "measure", "conf": 0.9, "xyxy": [150, y, 300, y + 40]},
        ]
    syms = front.merge(dets)

    def fake_map(_im):
        return StaffMap(
            staves=[
                Staff([Line(y=t + k * 10, x0=0, x1=300, thickness=1, score=0.9) for k in range(5)])
                for t in (100, 200, 300)
            ],
            lines=[],
            profile=np.zeros(1),
            ink_threshold=0,
            cover_threshold=0.0,
        )

    monkeypatch.setattr(stave_mod, "find_staves", fake_map)
    out = front._ink_staves_from(np.full((600, 320), 255, np.uint8), np.zeros((600, 320), np.uint8), syms)
    assert out is not None
    assert [round(st.y0, 1) for st in out] == [100.0, 200.0, 300.0]
    assert all(not (a.y0 <= b.y1 and b.y0 <= a.y1) for i, a in enumerate(out) for b in out[i + 1:])

    monkeypatch.setenv("COPISTERIA_DISABLE_FORK_FIXES", "1")
    disabled = front._ink_staves_from(np.full((600, 320), 255, np.uint8), np.zeros((600, 320), np.uint8), syms)
    assert disabled is not None and [round(st.y0, 1) for st in disabled] == [100.0, 300.0]
    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES")


def test_recover_missing_grand_staff_braces_uses_change_safe_token():
    lay = SimpleNamespace(
        syms=[
            _make_sym(0, "measure", "measure", [0, 100, 200, 160], staff=0),
            _make_sym(1, "measure", "measure", [0, 220, 200, 280], staff=1),
        ],
        staves=[
            SimpleNamespace(bars=[0], y0=100.0, y1=160.0, x0=0.0, x1=200.0, sp=15.0),
            SimpleNamespace(bars=[1], y0=220.0, y1=280.0, x0=0.0, x1=200.0, sp=15.0),
        ],
        systems=[SimpleNamespace(staves=[0, 1], columns=[[0], [0]])],
    )
    real = {"p": 1.0, "det": 1.0, "ev": 0.0}
    tok = {
        0: {"real": real, "cls": {"v": "measure"}, "key": {"v": 0}, "time": {"v": "4/4"}, "clef": {"v": "G2"}},
        1: {"real": real, "cls": {"v": "measure"}, "key": {"v": 0}, "time": {"v": "4/4"}, "clef": {"v": "F4"}},
    }
    page = np.full((340, 260), 255, np.uint8)
    page[140:221, 198:203] = 0
    rd = Reading(layout=lay, tok=tok)
    assert staves_grid.recover_missing_grand_staff_braces(rd, page) == 1
    assert len(lay.syms) == 3
    brace = lay.syms[-1]
    assert brace.cls == "grpSym_brace" and brace.fam == "grpSym"
    assert tok[brace.i] == {
        "real": {"v": 1, "det": 1, "p": 0.99},
        "cls": {"v": "grpSym_brace", "det": "grpSym_brace", "p": 0.99},
    }
    assert read.changes(rd) == []
    assert staves_grid.recover_missing_grand_staff_braces(rd, page) == 0


def test_fast_runs_duration_preservation_and_run_normalization():
    pick = fast_runs.pick_run_duration
    assert pick(8, bars=3, avail_beats=1.0) == ("note_32nd", 0.125)
    # Never downgrade 3-beam notes to 64th when the window cannot hold them as 32nds.
    assert pick(9, bars=3, avail_beats=1.0) is None
    assert pick(11, bars=3, avail_beats=1.0) is None
    assert pick(8, bars=4, avail_beats=1.0) == ("note_64th", 0.0625)
    assert pick(20, bars=4, avail_beats=1.0) is None
    assert pick(6, bars=2, avail_beats=2.0) is None

    bar0 = _make_sym(0, "measure", "measure", [0, 60, 500, 124], staff=0)
    bar1 = _make_sym(1, "measure", "measure", [0, 220, 500, 284], staff=1)
    beam_box = (120, 150, 360, 180)
    beam = _make_sym(2, "beam", "beam", list(beam_box), staff=0, bar=0)
    note_boxes, notes = [], []
    for idx in range(11):
        x0 = 128 + idx * 21
        y0 = 266 - idx * 8 if idx < 5 else 116 - (idx - 5) * 8
        staff = 1 if idx < 5 else 0
        box = (x0, y0, x0 + 12, y0 + 12)
        note_boxes.append(box)
        notes.append(_make_sym(10 + idx, "note_32nd", "note", list(box), staff=staff, bar=0))
    prev_note = _make_sym(30, "note_eighth", "note", [60, 250, 74, 264], staff=1, bar=0)
    next_note = _make_sym(31, "note_eighth", "note", [410, 70, 424, 84], staff=0, bar=0)
    gray_3 = _draw_beam_and_stems(520, 320, (120, 150, 360, 174), n_bars=3, note_boxes=note_boxes)
    gray = _draw_beam_and_stems(520, 320, beam_box, n_bars=4, note_boxes=note_boxes)
    tok = {
        0: {"time": {"v": "4/4", "p": 0.99}},
        1: {"time": {"v": "4/4", "p": 0.99}},
        30: {"cls": {"v": "note_eighth", "p": 0.99}, "grace": {"v": "none", "p": 1.0},
             "dots": {"v": 0, "p": 1.0}, "voice": {"v": 1, "p": 0.99}, "onset": 2.0},
        31: {"cls": {"v": "note_eighth", "p": 0.99}, "grace": {"v": "none", "p": 1.0},
             "dots": {"v": 0, "p": 1.0}, "voice": {"v": 1, "p": 0.99}, "onset": 3.75},
    }
    for idx, n in enumerate(notes):
        tok[n.i] = {
            "cls": {"v": "note_16th" if idx % 2 else "note_32nd", "p": 0.7},
            "grace": {"v": "acc" if idx >= 8 else "none", "p": 0.8},
            "tup": {"v": "none", "p": 0.9},
            "dots": {"v": 0, "p": 1.0},
            "voice": {"v": 2 if idx == 6 else 1, "p": 0.8},
            "pos": {"v": 19 if idx == 5 else 0, "p": 0.6},
            "onset": 3.0,
            "onset_beat_p": [0.1] * 4,
            "onset_frac_p": [0.1] * 12,
            "tup_p": [0.9, 0.1],
        }
    layout = SimpleNamespace(
        syms=[bar0, bar1, beam, *notes, prev_note, next_note],
        staves=[
            SimpleNamespace(bars=[0], y0=60.0, y1=124.0, sp=16.0),
            SimpleNamespace(bars=[1], y0=220.0, y1=284.0, sp=16.0),
        ],
        systems=[SimpleNamespace(staves=[0, 1])],
    )
    rd = SimpleNamespace(layout=layout, tok=tok)
    assert fast_runs.normalize_fast_beamed_runs(rd, gray_3) == 0
    changed = fast_runs.normalize_fast_beamed_runs(rd, gray)
    assert changed == 1
    expected_onsets = [round((2.8125 + idx * 0.0625) * 64) / 64 for idx in range(11)]
    for idx, n in enumerate(notes):
        assert tok[n.i]["cls"]["v"] == "note_64th"
        assert tok[n.i]["grace"]["v"] == "none"
        assert tok[n.i]["onset"] == expected_onsets[idx]
        assert tok[n.i]["voice"]["v"] == 1
        assert "onset_beat_p" not in tok[n.i]


def test_split_untyped_rests_xml_preserves_print_object():
    sample = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
        '<part id="P1"><measure number="1"><attributes><divisions>48</divisions></attributes>'
        '<note print-object="no"><rest/><duration>120</duration><voice>1</voice><staff>1</staff></note>'
        "</measure></part></score-partwise>"
    )
    split = fast_runs.split_untyped_rests_xml(sample, {1})
    assert split.count('print-object="no"') == 2
    assert "<type>half</type>" in split
    assert "<duration>96</duration>" in split


def test_two_note_tremolo_normalization_and_xml_upgrade():
    bar0 = _make_sym(0, "measure", "measure", [0, 60, 400, 124], staff=0)
    beam_box = (120, 100, 260, 126)
    beam = _make_sym(1, "beam", "beam", list(beam_box), staff=0, bar=0)
    n1 = _make_sym(10, "note_32nd", "note", [116, 62, 134, 78], staff=0, bar=0)
    d1 = _make_sym(11, "dots_1", "dots", [140, 66, 148, 74], staff=0, bar=0)
    n2 = _make_sym(12, "note_half", "note", [254, 42, 272, 58], staff=0, bar=0)
    d2 = _make_sym(13, "dots_1", "dots", [278, 46, 286, 54], staff=0, bar=0)
    prev = _make_sym(20, "note_quarter", "note", [40, 62, 56, 78], staff=0, bar=0)
    gray = _draw_beam_and_stems(420, 180, beam_box, n_bars=3, note_boxes=[])
    for n in (n1, n2):
        x0, y0, x1, y1 = (int(v) for v in n.box)
        gray[y0:y1, x0:x1] = 0
        gray[y0 + 3 : y1 - 3, x0 + 3 : x1 - 3] = 255
    tok = {
        0: {"time": {"v": "4/4"}},
        10: {"cls": {"v": "note_32nd"}, "dots": {"v": 0}, "voice": {"v": 1}, "onset": 1.0},
        12: {"cls": {"v": "note_half"}, "dots": {"v": 1}, "voice": {"v": 1}, "onset": 1.5},
        20: {"cls": {"v": "note_quarter"}, "dots": {"v": 0}, "voice": {"v": 1}, "onset": 0.0},
    }
    layout = SimpleNamespace(
        syms=[bar0, beam, n1, d1, n2, d2, prev],
        staves=[SimpleNamespace(bars=[0], y0=60.0, y1=124.0, sp=16.0)],
        systems=[SimpleNamespace(staves=[0])],
    )
    rd = SimpleNamespace(layout=layout, tok=tok)
    specs = tremolos.normalize_two_note_tremolos(rd, gray)
    assert specs == [
        tremolos.TremoloSpec(
            measure_number=1, staff_in_part=1, onset_start=1.0, onset_stop=2.5,
            half_beats=1.5, printed_type="half", printed_dots=1, bars=3,
        )
    ]
    assert tok[10]["cls"]["v"] == "note_quarter" and tok[10]["dots"]["v"] == 1
    assert tok[12]["onset"] == 2.5
    sample_xml = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
        '<part id="P1"><measure number="1"><attributes><divisions>24</divisions></attributes>'
        "<forward><duration>24</duration></forward>"
        "<note><pitch><step>C</step><octave>6</octave></pitch><duration>36</duration>"
        "<voice>1</voice><type>quarter</type><dot/><staff>1</staff></note>"
        "<note><pitch><step>C</step><octave>7</octave></pitch><duration>36</duration>"
        "<voice>1</voice><type>quarter</type><dot/><staff>1</staff></note>"
        "</measure></part></score-partwise>"
    )
    upgraded = tremolos.apply_tremolo_xml(sample_xml, specs)
    assert "<forward>" not in upgraded and "<rest />" in upgraded
    assert "<type>half</type>" in upgraded
    assert '<tremolo type="start">3</tremolo>' in upgraded
    assert '<tremolo type="stop">3</tremolo>' in upgraded


def test_beamed_triplet_normalization_and_incomplete_xml():
    bar0 = _make_sym(0, "measure", "measure", [0, 60, 500, 124], staff=0)
    bar1 = _make_sym(1, "measure", "measure", [0, 220, 500, 284], staff=1)
    beam_box = (300, 150, 400, 158)
    beam = _make_sym(2, "beam", "beam", list(beam_box), staff=0, bar=0)
    tnum = _make_sym(3, "tupletNum", "tuplet", [345, 162, 355, 178], staff=0, bar=0)
    n0 = _make_sym(10, "note_eighth", "note", [304, 224, 318, 238], staff=1, bar=0)
    n1 = _make_sym(11, "note_eighth", "note", [344, 96, 358, 110], staff=0, bar=0)
    n2 = _make_sym(12, "note_eighth", "note", [384, 88, 398, 102], staff=0, bar=0)
    beam2_box = (40, 200, 130, 208)
    beam2 = _make_sym(4, "beam", "beam", list(beam2_box), staff=1, bar=0)
    tnum2 = _make_sym(5, "tupletNum", "tuplet", [80, 180, 90, 196], staff=1, bar=0)
    m0 = _make_sym(20, "note_eighth", "note", [44, 240, 58, 254], staff=1, bar=0)
    m2 = _make_sym(21, "note_eighth", "note", [114, 232, 128, 246], staff=1, bar=0)
    gray = np.full((320, 520), 255, dtype=np.uint8)
    g1 = _draw_beam_and_stems(
        520, 320, beam_box, n_bars=1, note_boxes=[tuple(int(v) for v in n.box) for n in (n0, n1, n2)]
    )
    g2 = _draw_beam_and_stems(
        520, 320, beam2_box, n_bars=1, note_boxes=[tuple(int(v) for v in n.box) for n in (m0, m2)]
    )
    gray = np.minimum(gray, np.minimum(g1, g2))
    tok = {
        0: {"time": {"v": "4/4"}, "clef": {"v": "G2"}},
        1: {"time": {"v": "4/4"}, "clef": {"v": "G2"}},
        10: {"cls": {"v": "note_eighth"}, "tup": {"v": "none"}, "voice": {"v": 1}, "pos": {"v": 4}, "onset": 3.0},
        11: {"cls": {"v": "note_eighth"}, "tup": {"v": "3/2"}, "voice": {"v": 1}, "pos": {"v": 7}, "onset": 3.3333},
        12: {"cls": {"v": "note_eighth"}, "tup": {"v": "3/2"}, "voice": {"v": 2}, "pos": {"v": 8}, "onset": 3.6667},
        20: {"cls": {"v": "note_eighth"}, "tup": {"v": "none"}, "voice": {"v": 1}, "pos": {"v": -6}, "onset": 0.0},
        21: {"cls": {"v": "note_eighth"}, "tup": {"v": "3/2"}, "voice": {"v": 1}, "pos": {"v": -3}, "onset": 0.6667},
    }
    layout = SimpleNamespace(
        syms=[bar0, bar1, beam, tnum, beam2, tnum2, n0, n1, n2, m0, m2],
        staves=[
            SimpleNamespace(bars=[0], y0=60.0, y1=124.0, sp=16.0),
            SimpleNamespace(bars=[1], y0=220.0, y1=284.0, sp=16.0),
        ],
        systems=[SimpleNamespace(staves=[0, 1])],
    )
    rd = SimpleNamespace(layout=layout, tok=tok)
    incomplete = triplets.normalize_beamed_triplets(rd, gray)
    assert incomplete == [triplets.IncompleteTripletSpec(1, 2, 0.0)]
    assert n0.staff == 0
    for sym, expected_on in ((n0, 3.0), (n1, 3.3333), (n2, 3.6667)):
        assert tok[sym.i]["tup"]["v"] == "3/2"
        assert tok[sym.i]["voice"]["v"] == 1
        assert abs(tok[sym.i]["onset"] - expected_on) < 1e-3
    sample_xml = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
        '<part id="P1"><measure number="1"><attributes><divisions>24</divisions></attributes>'
        "<note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration>"
        "<voice>5</voice><type>eighth</type>"
        "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>"
        "<staff>2</staff></note>"
        "<forward><duration>8</duration></forward>"
        "<note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration>"
        "<voice>5</voice><type>eighth</type>"
        "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>"
        "<staff>2</staff></note>"
        "</measure></part></score-partwise>"
    )
    upgraded = triplets.apply_incomplete_triplet_xml(sample_xml, incomplete)
    assert "<forward>" not in upgraded and "<rest />" in upgraded
    assert 'type="start"' in upgraded and 'type="stop"' in upgraded


def _simple_bar_reading(*, image=None, brace=False):
    dets = []
    for y in (100, 220):
        dets += [
            {"cls": "measure", "conf": 0.6, "xyxy": [0, y, 150, y + 40]},
            {"cls": "measure", "conf": 0.6, "xyxy": [150, y, 300, y + 40]},
        ]
    L = front.build(dets, 300, 400)
    real = {"p": 1.0, "det": 1.0, "ev": 0.0}
    tok = {}
    clefs = ("G2", "F4") if brace else ("G2", "G2")
    for s in L.syms:
        staff_pos = next((k for k, st in enumerate(L.staves) if s.i in st.bars), 0)
        tok[s.i] = {
            "real": real, "cls": {"v": "measure"}, "key": {"v": 0},
            "time": {"v": "4/4"}, "clef": {"v": clefs[staff_pos % 2]},
        }
    return Reading(layout=L, tok=tok)


def test_write_wires_brace_recovery_and_xml_post_hooks(monkeypatch):
    monkeypatch.setenv("COPISTERIA_DISABLE_FORK_FIXES", "1")
    rd = _simple_bar_reading(brace=True)
    page = np.full((400, 320), 255, np.uint8)
    page[140:221, 148:153] = 0
    page[140:221, 298:303] = 0
    xml_disabled = write.write(rd, image=page)
    assert not any(s.cls == "grpSym_brace" for s in rd.layout.syms)
    assert "<score-partwise" in xml_disabled

    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES")
    rd2 = _simple_bar_reading(brace=True)
    xml = write.write(rd2, image=page)
    braces = [s for s in rd2.layout.syms if s.cls == "grpSym_brace"]
    assert len(braces) == 1
    assert read.changes(rd2) == []
    assert part_staves(xml) == "2"


def part_staves(xml: str) -> str:
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml.split("\n", 2)[2])
    return root.findtext(".//attributes/staves") or ""


def test_write_applies_fast_run_xml_split_from_reading_attributes(monkeypatch):
    dets = [
        {"cls": "measure", "conf": 0.9, "xyxy": [0, 100, 200, 140]},
        {"cls": "note_quarter", "conf": 0.9, "xyxy": [50, 115, 60, 125], "attrs": {"staff_position": "0"},
         "attr_p": {"staff_position": 0.9}},
        {"cls": "note_eighth", "conf": 0.9, "xyxy": [100, 115, 110, 125], "attrs": {"staff_position": "0"},
         "attr_p": {"staff_position": 0.9}},
    ]
    L = front.build(dets, 300, 300)
    real = {"real": {"p": 1.0, "det": 1.0, "ev": 0}}
    tok = {}
    for s in L.syms:
        if s.fam == "measure":
            tok[s.i] = {**real, "cls": {"v": "measure"}, "key": {"v": 0}, "time": {"v": "4/4"},
                        "clef": {"v": "G2"}}
        else:
            tok[s.i] = {**real, "cls": {"v": s.cls}, "dots": {"v": 0}, "pos": {"v": 0},
                        "voice": {"v": 1}, "tup": {"v": "none"}, "alter": {"v": 0},
                        "grace": {"v": "none"}, "chord": 0.0, "tie": 0.0}
    rd = Reading(layout=L, tok=tok)
    plain = write.write(rd)
    assert '<rest />' in plain and "<type>half</type>" not in plain
    rd._omr_fast_run_measures = {1}
    monkeypatch.setitem(FIX_FLAGS, "fast_runs", True)
    split = write.write(rd)
    assert '<rest />' in split and "<type>half</type>" in split
    monkeypatch.setenv("COPISTERIA_DISABLE_FORK_FIXES", "1")
    disabled = write.write(rd)
    assert "<type>half</type>" not in disabled
    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES")


def test_measure_neighbor_peaks_recovers_suppressed_neighbor(monkeypatch):
    import torch
    from copisteria.detector.small import arch2

    # Build a minimal PeakRelational stub (only decode_out + _cells + _run needed).
    model = arch2.PeakRelational.__new__(arch2.PeakRelational)
    torch.nn.Module.__init__(model)
    model.n_cls = 2
    model.stride = 8
    model.k_infer = 16
    model.measure_cls = 0

    H, W = 5, 5
    obj = torch.full((1, 1, H, W), -10.0)
    obj[0, 0, 2, 2] = 4.0   # measure peak (sigmoid ~0.98)
    obj[0, 0, 2, 3] = 2.0   # suppressed neighbour cell (sigmoid ~0.88)
    out = {"obj": obj, "f": torch.zeros((1, 1, H, W)), "reg": torch.zeros((1, 4, H, W))}

    def fake_run(_out_b, cy, cx, _pad):
        n = cy.shape[1]
        logits = torch.full((1, n, model.n_cls + 1), -10.0)
        ref = torch.zeros((1, n, 4))
        attr = torch.zeros((1, n, arch2.N_ATTR))
        r = torch.zeros((1, n, 4))
        for i in range(n):
            y, x = int(cy[0, i]), int(cx[0, i])
            if (y, x) == (2, 2):
                logits[0, i, 0] = 6.0  # measure
                r[0, i, :2] = 2.0      # larger box so IoU with neighbour is low
            elif (y, x) == (2, 3):
                logits[0, i, 1] = 6.0  # notehead
        return logits, ref, attr, r

    model._run = fake_run
    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES", raising=False)
    dets = model.decode_out(out, thresh=0.05)
    assert sorted(dets[0]["cls"].tolist()) == [0, 1]

    monkeypatch.setenv("COPISTERIA_DISABLE_FORK_FIXES", "1")
    dets_off = model.decode_out(out, thresh=0.05)
    assert dets_off[0]["cls"].tolist() == [0]
    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES")


def _barline_reading(boxes, note_xs, durations=(), *, time="4/4", ink=True):
    """A minimal single-staff reading for bar-line revision tests."""
    from types import SimpleNamespace
    from copisteria.front import Layout, Staff, System, Sym

    syms = []
    tok = {}
    for b_i, box in enumerate(boxes):
        s = Sym(i=len(syms), cls="measure", post={}, p=0.6, n=1, box=box, staff=0, bar=b_i)
        syms.append(s)
        tok[s.i] = {"real": {"p": 1.0}, "cls": {"v": "measure"}, "time": {"v": time}}
    # one voice of notes in each bar: (bar index, x) -> duration
    for n_i, (bar, x) in enumerate(note_xs):
        d = durations[n_i] if n_i < len(durations) else Fraction(1)
        cls = {Fraction(4): "note_whole", Fraction(2): "note_half", Fraction(1): "note_quarter",
               Fraction(1, 2): "note_eighth"}.get(d, "note_quarter")
        s = Sym(i=len(syms), cls=cls, post={}, p=1.0, n=1, box=(x - 5, 60, x + 5, 70), staff=0, bar=bar)
        syms.append(s)
        tok[s.i] = {"real": {"p": 1.0}, "cls": {"v": cls}, "dots": {"v": 0}, "tup": {"v": "none"},
                    "voice": {"v": 1}, "onset": 0.0, "chord": 0.0, "grace": {"v": "none"}}
    staff = Staff(bars=[0] if boxes else [], sp=10.0, y0=50.0, y1=90.0, x0=boxes[0][0] if boxes else 0.0,
                  x1=boxes[-1][2] if boxes else 0.0)
    if len(boxes) > 1:
        staff.bars = list(range(len(boxes)))
    layout = Layout(syms=syms, staves=[staff], systems=[System(staves=[0], columns=[staff.bars])],
                    sp=10.0, width=300.0, height=160.0, ink=ink)
    return Reading(layout=layout, tok=tok)


def test_barline_revision_v2_missed_cut_recovery_and_front_apply(monkeypatch):
    from fractions import Fraction
    from types import SimpleNamespace

    # one overfull 4/4 bar (8 quarters) with a full-height ink stroke at x=160 clear of every note head
    note_xs = [(0, 30), (0, 70), (0, 110), (0, 150), (0, 190), (0, 230), (0, 260), (0, 280)]
    rd = _barline_reading([(20, 50, 290, 90)], note_xs, durations=[Fraction(1)] * 8)
    # move note heads clear of the stroke column: use narrow heads away from x=160
    for s in rd.layout.syms:
        if s.fam == "note" and s.cx == 150:
            s.box = (130.0, 60.0, 140.0, 70.0)
        elif s.fam == "note" and s.cx == 190:
            s.box = (180.0, 60.0, 190.0, 70.0)
    gray = np.full((160, 320), 255, dtype=np.uint8)
    gray[50:90, 159:162] = 0
    cuts = revise.revised_bar_lines(rd, gray)
    assert list(cuts) == [0] and len(cuts[0]) == 1
    assert abs(cuts[0][0] - 160.0) <= 2.0

    # front applies the forced cut on the ink path (single staff, with music on both sides)
    monkeypatch.setitem(FIX_FLAGS, "barline_revision_v2", True)
    measure = _make_sym(0, "measure", "measure", [20, 50, 290, 90])
    measure.p = 0.6
    note_a = _make_sym(1, "note_quarter", "note", [90, 60, 100, 70], staff=0, bar=0)
    note_a.p = 0.9
    note_b = _make_sym(2, "note_quarter", "note", [210, 60, 220, 70], staff=0, bar=0)
    note_b.p = 0.9
    syms = [measure, note_a, note_b]
    staves = [SimpleNamespace(bars=[0], sp=10.0, y0=50.0, y1=90.0, x0=20.0, x1=290.0,
                              system=0, pos=0, mid=70.0, line_x0=None)]
    sy = SimpleNamespace(staves=[0], columns=[[0]])
    mask = np.zeros((160, 320), dtype=bool)
    monkeypatch.setattr(front, "_FORCED", {0: list(cuts[0])})
    front._segment(syms, staves, sy, mask)
    assert len(staves[0].bars) == 2
    assert abs(syms[staves[0].bars[0]].box[2] - cuts[0][0]) <= 2.0


def test_box_path_missed_cut_split_layout_ink_false(monkeypatch):
    from fractions import Fraction
    from types import SimpleNamespace

    # Layout.ink=False (box path): the readings still recover a missed cut from a full-height stroke
    note_xs = [(0, 30), (0, 70), (0, 110), (0, 150), (0, 190), (0, 230), (0, 260), (0, 280)]
    rd = _barline_reading([(20, 50, 290, 90)], note_xs, durations=[Fraction(1)] * 8, ink=False)
    for s in rd.layout.syms:
        if s.fam == "note" and s.cx == 150:
            s.box = (130.0, 60.0, 140.0, 70.0)
        elif s.fam == "note" and s.cx == 190:
            s.box = (180.0, 60.0, 190.0, 70.0)
    gray = np.full((160, 320), 255, dtype=np.uint8)
    gray[50:90, 159:162] = 0
    cuts = revise.revised_bar_lines(rd, gray)
    assert list(cuts) == [0] and len(cuts[0]) == 1
    assert abs(cuts[0][0] - 160.0) <= 2.0

    # front box path (_reconcile): splitting keeps the original measure symbol as the left bar
    measure = _make_sym(0, "measure", "measure", [20, 50, 290, 90])
    measure.p = 0.6
    staves = [SimpleNamespace(bars=[0], sp=10.0, y0=50.0, y1=90.0, x0=20.0, x1=290.0,
                              system=0, pos=0, mid=70.0, line_x0=None)]
    sy = SimpleNamespace(staves=[0], columns=[[0]])
    syms = [measure]
    monkeypatch.setattr(front, "_FORCED", {0: list(cuts[0])})
    front._reconcile(syms, staves, sy, ref=0)
    assert len(staves[0].bars) == 2
    assert staves[0].bars[0] == 0                    # original symbol kept, not orphaned
    assert syms[staves[0].bars[0]].box[2] == syms[staves[0].bars[1]].box[0]
    assert abs(syms[staves[0].bars[0]].box[2] - cuts[0][0]) <= 2.0
    assert set(staves[0].bars) == {s.i for s in syms if s.fam == "measure"}


def test_read_revised_v2_flag_fallback_routes_to_old_revision(monkeypatch):
    rd = SimpleNamespace(layout=SimpleNamespace(syms=[], staves=[], systems=[]), tok={})
    calls = []

    def fake_read(*args, **kwargs):
        calls.append(kwargs)
        return rd

    monkeypatch.setattr(read, "read", fake_read)
    monkeypatch.setattr(revise, "missed_bar_lines", lambda _rd, _image: {0: [123.0]})
    monkeypatch.setattr(revise, "revised_bar_lines", lambda _rd, _image: {0: [45.0]})
    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES", raising=False)

    monkeypatch.setitem(FIX_FLAGS, "barline_revision_v2", False)
    calls.clear()
    assert revise.read_revised([], 300, 300, model=None, image=None) is rd
    assert calls[0].get("cuts") is None
    assert len(calls) == 2
    assert calls[1]["cuts"] == {0: [123.0]}

    monkeypatch.setitem(FIX_FLAGS, "barline_revision_v2", True)
    calls.clear()
    assert revise.read_revised([], 300, 300, model=None, image=None) is rd
    assert len(calls) == 2
    assert calls[1]["cuts"] == {0: [45.0]}


def test_system_right_ignores_interior_cut_and_bounds_margin_marks():
    st = SimpleNamespace(y0=50.0, y1=90.0, sp=10.0)
    S = [st]
    syms = [
        _make_sym(0, "barLine_single", "barLine", [145, 50, 155, 90]),   # interior cut x=150
        _make_sym(1, "note_quarter", "note", [360, 60, 380, 70]),       # music just past a truncated right
        _make_sym(2, "barLine_single", "barLine", [430, 50, 436, 90]),   # stray right-margin mark x=433
        _make_sym(3, "note_quarter", "note", [440, 60, 450, 70]),       # stray margin music
    ]
    for s in syms:
        s.p = 0.9
    right = 300.0
    sp = 10.0
    # a normal interior forced cut does not extend the right end to the stray margin mark
    assert front._system_right(syms, S, right, [150.0], sp) == right
    # a forced cut beyond a truncated right end extends to it and nearby music, but not to the stray mark
    ext = front._system_right(syms, S, right, [340.0], sp)
    assert ext >= 340.0
    assert ext >= 380.5
    assert ext < 430.0


def test_rhythm_anchors_exclude_whole_rests_whole_notes_and_chord_members():
    from copisteria.front import Sym

    syms = []
    tok = {}

    def add(cls, bar, x, *, chord=0.0, voice=1):
        s = Sym(i=len(syms), cls=cls, post={}, p=1.0, n=1, box=(x - 5, 60, x + 5, 70),
                staff=0, bar=bar)
        syms.append(s)
        tok[s.i] = {
            "real": {"p": 1.0}, "cls": {"v": cls}, "onset": 0.0, "onset_p": 0.99,
            "voice": {"v": voice}, "chord": chord, "grace": {"v": "none"},
        }
        return s

    quarter = add("note_quarter", 0, 30)
    add("note_whole", 0, 60)
    add("rest_whole", 0, 90)
    add("rest_quarter", 1, 120)
    add("note_quarter", 1, 150, chord=1.0)
    eighth = add("note_eighth", 1, 180)
    layout = SimpleNamespace(syms=syms,
                             systems=[SimpleNamespace(staves=[0], columns=[[0, 1]])])
    rd = Reading(layout=layout, tok=tok)
    anchors = write._rhythm_anchors(rd)
    got = sorted((col, entry[5]) for (_, col), entries in anchors.items()
                 for entry in entries)
    assert got == [(0, quarter.i), (1, eighth.i)]


def test_combined_v3_features_and_global_disable(monkeypatch):
    from fractions import Fraction
    from copisteria import links
    from copisteria.scorepipe_fixes import FIX_FLAGS
    from .test_front_write import det, staff_row, _tokens, _dist, _uncertain_syncopated_dist

    monkeypatch.delenv("COPISTERIA_DISABLE_FORK_FIXES", raising=False)
    monkeypatch.setitem(FIX_FLAGS, "part_plan_v2", True)
    monkeypatch.setitem(FIX_FLAGS, "barline_revision_v2", True)
    monkeypatch.setitem(FIX_FLAGS, "joint_rhythm_dp", True)
    assert enabled("part_plan_v2") and enabled("barline_revision_v2") and enabled("joint_rhythm_dp")

    # 1. part_plan_v2: a 3-staff organ brace forms one 3-staff part
    staves = [SimpleNamespace(bars=[], sp=10.0, y0=y, y1=y + 40, x0=20.0, x1=380.0, mid=y + 20)
              for y in (0, 100, 200)]
    brace = _make_sym(0, "grpSym_brace", "grpSym", [10, 0, 18, 240])
    plan_layout = SimpleNamespace(syms=[brace], staves=staves,
                                  systems=[SimpleNamespace(staves=[0, 1, 2], columns=[[0], [0], [0]])])
    plan_rd = SimpleNamespace(layout=plan_layout, tok={0: _real_tok("grpSym_brace")})
    assert write._plan_parts(plan_rd) == [write.PartPlan(staves=[0, 1, 2])]

    # 2. barline_revision_v2: box-path (Layout.ink=False) missed-cut recovery is routed and applied
    note_xs = [(0, 30), (0, 70), (0, 110), (0, 150), (0, 190), (0, 230), (0, 260), (0, 280)]
    line_rd = _barline_reading([(20, 50, 290, 90)], note_xs,
                               durations=[Fraction(1)] * 8, ink=False)
    for s in line_rd.layout.syms:
        if s.fam == "note" and s.cx == 150:
            s.box = (130.0, 60.0, 140.0, 70.0)
        elif s.fam == "note" and s.cx == 190:
            s.box = (180.0, 60.0, 190.0, 70.0)
    gray = np.full((160, 320), 255, dtype=np.uint8)
    gray[50:90, 159:162] = 0
    calls = []

    def fake_read(*args, **kwargs):
        calls.append(kwargs)
        return line_rd

    monkeypatch.setattr(read, "read", fake_read)
    monkeypatch.setattr(revise, "_apply_fork_reading_fixes", lambda rd, image: rd)
    assert revise.read_revised([], 320, 160, model=None, image=gray) is line_rd
    assert len(calls) == 2 and calls[1]["cuts"] and not calls[0].get("cuts")

    # 3. joint_rhythm_dp: cross-staff anchor aligns an uncertain syncopated onset
    monkeypatch.setattr(links, "load", lambda: None)
    dets = staff_row(100, [0, 150, 300]) + staff_row(180, [0, 150, 300]) + [
        det("note_quarter", (25, 115, 35, 125), staff_position=0),
        det("note_eighth", (95, 115, 105, 125), staff_position=0),
        det("note_eighth", (25, 195, 35, 205), staff_position=0),
        det("note_eighth", (95, 195, 105, 205), staff_position=0),
    ]
    L = front.build(dets, 300, 300)
    tok = _tokens(L)
    notes = sorted((s for s in L.syms if s.fam == "note"), key=lambda s: (s.staff, s.cx))
    specs = [
        (notes[0], "note_quarter", 0.0, 0.99, _dist(0.0)),
        (notes[1], "note_eighth", 1.0, 0.99, _dist(1.0)),
        (notes[2], "note_eighth", 0.0, 0.99, _dist(0.0)),
        (notes[3], "note_eighth", 0.75, 0.25, _uncertain_syncopated_dist()),
    ]
    for s, cls, onset, p, dist in specs:
        tok[s.i].update({
            "cls": {"v": cls}, "onset": onset, "onset_p": p,
            "onset_beat_p": dist["beat"], "onset_frac_p": dist["frac"], "tup_p": dist["tup"],
        })
    rhythm_rd = Reading(layout=L, tok=tok)

    def forward_quarters(xml):
        import xml.etree.ElementTree as ET

        root = ET.fromstring(xml.split("\n", 2)[2])
        part = root.findall("part")[1]
        div = int(part.findtext("measure/attributes/divisions"))
        fw = part.find("measure/forward")
        return Fraction(int(fw.findtext("duration")), div)

    assert forward_quarters(write.write(rhythm_rd)) == Fraction(1, 2)

    # global kill switch disables all three features together
    monkeypatch.setenv("COPISTERIA_DISABLE_FORK_FIXES", "1")
    assert not enabled("part_plan_v2")
    assert not enabled("barline_revision_v2")
    assert not enabled("joint_rhythm_dp")
    assert write._plan_parts(plan_rd) == [write.PartPlan([0]), write.PartPlan([1]), write.PartPlan([2])]
    calls.clear()
    assert revise.read_revised([], 320, 160, model=None, image=gray) is line_rd
    assert len(calls) == 1 and not calls[0].get("cuts")
    assert forward_quarters(write.write(rhythm_rd)) == Fraction(1, 4)
