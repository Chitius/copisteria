from fractions import Fraction

import xml.etree.ElementTree as ET

from copisteria import front, write
from copisteria.read import Reading
from copisteria.vocab import CLS_ID


def det(cls, box, conf=0.9, **attrs):
    d = {"cls": cls, "conf": conf, "xyxy": list(box)}
    if attrs:
        d["attrs"] = {k: str(v) for k, v in attrs.items()}
        d["attr_p"] = {k: 0.9 for k in attrs}
    return d


def staff_row(y0, xs, sp=10.0):
    return [det("measure", (a, y0, b, y0 + 4 * sp)) for a, b in zip(xs, xs[1:])]


def test_merge_same_family_only():
    syms = front.merge([det("note_quarter", (0, 0, 10, 10), 0.8), det("note_half", (1, 0, 11, 10), 0.4),
                        det("dots_1", (0, 0, 10, 10), 0.5)])
    assert len(syms) == 2
    note = next(s for s in syms if s.fam == "note")
    assert note.cls == "note_quarter" and note.n == 2
    assert abs(note.post[CLS_ID["note_quarter"]] - 0.8 / 1.2) < 1e-6
    assert abs(note.p - (1 - 0.2 * 0.6)) < 1e-6


def test_staff_chains_across_a_missed_bar_and_fills_it():
    dets = staff_row(100, [0, 100, 200]) + staff_row(100, [300, 400])        # bar 200-300 missed
    dets.append(det("note_quarter", (240, 115, 250, 125), staff_position=0))
    L = front.build(dets, 500, 300)
    assert len(L.staves) == 1
    st = L.staves[0]
    assert len(st.bars) == 4
    gap = L.syms[st.bars[2]]
    assert gap.synthetic and gap.box[0] == 200 and gap.box[2] == 300
    note = next(s for s in L.syms if s.fam == "note")
    assert note.bar == 2


def test_aligned_staves_form_a_system_unaligned_do_not(monkeypatch):
    from copisteria import links
    monkeypatch.setattr(links, "load", lambda: None)              # the hand rule, not the fitted model
    dets = staff_row(100, [0, 100, 210, 300]) + staff_row(180, [0, 101, 209, 300]) + \
        staff_row(400, [0, 140, 230, 300])
    L = front.build(dets, 400, 600)
    assert [sy.staves for sy in L.systems] == [[0, 1], [2]]


def test_a_scans_frame_is_not_ink():
    import numpy as np
    page = np.full((400, 300), 230, np.uint8)
    page[100:104, 50:250] = 40                                    # a staff line
    page[60:300, 50:52] = 40                                      # a system's opening line
    framed = page.copy()
    framed[:, :12] = 25                                           # the scanner bed around the sheet
    framed[:, -9:] = 25
    framed[:10, :] = 25
    assert front.unframe(page) is page                            # no frame: the page as it is
    assert (front.ink_mask(framed) == front.ink_mask(page)).all()
    gap = front.ink_mask(framed)[150:250]                         # the gap below the staff, left of the line
    assert not gap[:, :45].any() and gap[:, 50:52].all()


def test_a_thick_frame_round_a_dense_page_ends_where_the_paper_starts():
    import numpy as np
    page = np.full((400, 300), 230, np.uint8)
    page[50:351:6, 40:261] = 40                                   # dense staff lines: 13 % of every column is ink
    page[50:351, 60:62] = 40                                      # a system's opening line
    page[:40] = 25                                                # a thick scanner bed on every side: with it,
    page[-40:] = 25                                               # a third of every column is ink
    page[:, :30] = 25
    page[:, -30:] = 25
    x0, y0, x1, y1 = front._frame(front._dark(page))
    assert 30 <= x0 <= 36 and 40 <= y0 <= 46 and 264 <= x1 <= 270 and 354 <= y1 <= 360
    assert front.ink_mask(page)[100:300, 60].all()                # the opening line is still ink


def test_pitch_under_clefs():
    assert write._pitch("G2", 0) == ("B", 4)
    assert write._pitch("G2", -6) == ("C", 4)
    assert write._pitch("F4", 0) == ("D", 3)
    assert write._pitch("C3", 0) == ("C", 4)
    assert write._pitch("G2_8b", 0) == ("B", 3)


def test_durations():
    assert write._duration("quarter", 1, "none") == Fraction(3, 2)
    assert write._duration("eighth", 0, "3/2") == Fraction(1, 3)
    assert write._duration("half", 2, "none") == Fraction(7, 2)


def _reading(L, tok):
    return Reading(layout=L, tok=tok)


def test_write_one_bar():
    dets = staff_row(100, [0, 200]) + [det("note_quarter", (50, 115, 60, 125), staff_position=0),
                                      det("note_quarter", (100, 115, 110, 125), staff_position=2),
                                      det("meterSig_2_4", (20, 100, 30, 140))]
    L = front.build(dets, 300, 300)
    tok = {}
    for s in L.syms:
        if s.fam == "measure":
            tok[s.i] = {"real": {"p": 1.0, "det": 1.0, "ev": 0}, "cls": {"v": "measure"},
                        "key": {"v": -1}, "time": {"v": "2/4"}, "clef": {"v": "G2"}}
        elif s.fam == "meterSig":
            tok[s.i] = {"real": {"p": 1.0, "det": 1.0, "ev": 0}, "cls": {"v": "meterSig_2_4"}}
        else:
            pos = 0 if s.cx < 80 else 2
            tok[s.i] = {"real": {"p": 1.0, "det": 1.0, "ev": 0}, "cls": {"v": "note_quarter"}, "dots": {"v": 0},
                        "pos": {"v": pos}, "voice": {"v": 1}, "tup": {"v": "none"}, "alter": {"v": "key" if pos == 0 else 0},
                        "grace": {"v": "none"}, "chord": 0.0, "tie": 0.0}
    xml = write.write(_reading(L, tok))
    root = ET.fromstring(xml.split("\n", 2)[2])
    notes = root.findall(".//note")
    assert [n.findtext("pitch/step") for n in notes] == ["B", "D"]
    assert notes[0].findtext("pitch/alter") == "-1"
    assert root.findtext(".//key/fifths") == "-1" and root.findtext(".//time/beats") == "2"


def _tied_bar(curves, ties=(1.0, 0.0, 0.0, 0.0)):
    """One 4/4 bar of four quarter Bs, the first read as tied, with these curves drawn; its notes as written."""
    xs = (40, 80, 120, 160)
    dets = staff_row(100, [0, 200]) + [det("meterSig_4_4", (10, 100, 20, 140))]
    dets += [det("note_quarter", (x - 5, 115, x + 5, 125), staff_position=0) for x in xs]
    dets += [det("curve", box) for box in curves]
    L = front.build(dets, 300, 300)
    tok = {}
    for s in L.syms:
        real = {"real": {"p": 1.0, "det": 1.0, "ev": 0}}
        if s.fam == "measure":
            tok[s.i] = {**real, "cls": {"v": "measure"}, "key": {"v": 0}, "time": {"v": "4/4"}, "clef": {"v": "G2"}}
        elif s.fam == "meterSig":
            tok[s.i] = {**real, "cls": {"v": "meterSig_4_4"}}
        elif s.cls == "curve":
            tok[s.i] = {**real, "cls": {"v": "curve"}}
        else:
            tok[s.i] = {**real, "cls": {"v": "note_quarter"}, "dots": {"v": 0}, "pos": {"v": 0}, "voice": {"v": 1},
                        "tup": {"v": "none"}, "alter": {"v": 0}, "grace": {"v": "none"}, "chord": 0.0,
                        "tie": ties[xs.index(round(s.cx))]}
    root = ET.fromstring(write.write(_reading(L, tok)).split("\n", 2)[2])
    return root.findall(".//note")


def test_a_tie_needs_the_page_to_agree():
    ties = lambda notes: [[t.get("type") for t in n.findall("tie")] for n in notes]     # noqa: E731
    # drawn between the two heads: a tie
    assert ties(_tied_bar([(46, 125, 74, 131)])) == [["start"], ["stop"], [], []]
    # no curve found (a short tie is often missed), the partner the next note: still a tie
    assert ties(_tied_bar([])) == [["start"], ["stop"], [], []]
    # the curve starting at the note ends two notes on: a slur, not a tie
    notes = _tied_bar([(44, 126, 156, 134)])
    assert ties(notes) == [[], [], [], []]
    assert [s.get("type") for s in notes[0].findall("notations/slur")] == ["start"]


def test_chord_member_joins_nearest_root():
    E = write.Event
    root, member, other = E(x=10, kind="note", typ="quarter"), E(x=11, kind="note", typ="eighth", chord=True), \
        E(x=40, kind="note", typ="quarter")
    vs = write._voices([member, other, root], sp=10)
    evs = vs[1]
    assert [e is m for e, m in zip(evs, (root, member, other))] == [True, True, True]
    assert member.chord and member.dur == root.dur == 1


def test_lone_member_stands_alone_and_tuplets_close():
    E = write.Event
    a = E(x=10, kind="note", typ="eighth", tup="3/2")
    b = E(x=20, kind="note", typ="eighth", tup="3/2", chord=True)      # no root within 1.5 sp: its own onset
    c = E(x=30, kind="note", typ="eighth", tup="3/2")
    write._voices([a, b, c], sp=5)
    assert not b.chord
    assert (a.tuplet_mark, b.tuplet_mark, c.tuplet_mark) == ("start", "", "stop")
    assert a.dur == Fraction(1, 3)


def _staff_bar(*voices, meter="3/4"):
    return {"voices": dict(enumerate(voices, 1)), "marks": {"meter": False, "right": None},
            "state": {"time": meter}}


def test_an_overfull_voice_is_cut_at_the_length_most_staves_give_the_bar():
    E = write.Event
    q = lambda x, **kw: E(x=x, kind="note", typ="quarter", dur=Fraction(1), **kw)         # noqa: E731
    full = [q(10), q(20), q(30)]
    over = [q(10, beams=[(1, "begin")]), q(20, beams=[(1, "end")]), E(x=30, kind="note", typ="half", dur=Fraction(2)),
            E(x=40, kind="mrest", tie_stop=True)]
    over[2].tie = True
    over[3].step, over[3].octave = over[2].step, over[2].octave
    built = [[{"staves": [_staff_bar(full)]}], [{"staves": [_staff_bar(over)]}], [{"staves": [_staff_bar(list(full))]}]]
    assert write._column_lengths(built) == [3]                       # 3, 5 + a bar, 3: the bar is 3 beats
    out = write._chop(over, Fraction(3))
    assert [(e.typ, e.dur) for e in out] == [("quarter", 1), ("quarter", 1), ("quarter", 1)]    # the half ends at 3
    assert not out[2].tie                                            # its partner was cut away
    assert write._chop(full, Fraction(3)) is full                    # a voice in time is left as it is


def test_a_cut_closes_the_beams_and_tuplets_it_breaks():
    E = write.Event
    t = lambda x, mark="": E(x=x, kind="note", typ="eighth", tup="3/2", dur=Fraction(1, 3), tuplet_mark=mark)  # noqa
    evs = [E(x=0, kind="note", typ="half", dur=Fraction(2))] + [t(10, "start"), t(20), t(30, "stop")]
    for e, b in zip(evs[1:], ("begin", "continue", "end")):
        e.beams = [(1, b)]
    out = write._chop(evs, Fraction(8, 3))                           # the last triplet eighth falls past the cut
    assert len(out) == 3
    assert (out[1].tuplet_mark, out[2].tuplet_mark) == ("start", "stop")
    assert (out[1].beams, out[2].beams) == ([(1, "begin")], [(1, "end")])


def test_a_cut_keeps_a_later_dropped_slur_start_past_an_earlier_dropped_stop():
    E = write.Event
    q = lambda x, slurs=(): E(x=x, kind="note", typ="quarter", dur=Fraction(1), slurs=list(slurs))  # noqa: E731
    n0, n1 = q(10), q(20, [("start", 1)])
    n2, n3 = q(30, [("stop", 1)]), q(40, [("start", 1)])
    out = write._chop([n0, n1, n2, n3], Fraction(2))
    assert out == [n0, n1]
    assert n1.slurs == [("start", 1)]


def test_a_cut_moves_dropped_staff_spanners_to_the_last_note_without_duplicates():
    E = write.Event
    q = lambda x: E(x=x, kind="note", typ="quarter", dur=Fraction(1))  # noqa: E731
    n0, n1, n2, n3 = q(10), q(20), q(30), q(40)
    pedal_start, octave_start, words_start = ("pedal", "start", True), ("octave", ("down", 8), False), \
        ("words_dashes", "cresc.", True)
    pedal_stop, octave_stop, dashes_stop = ("pedal", "stop", True), ("octave", ("stop", 8), False), \
        ("dashes_stop", None, True)
    n1.pre = [pedal_start]
    n1.post = [octave_stop]
    n2.pre = [pedal_start, pedal_start, octave_start, words_start]
    n2.post = [pedal_stop]
    n3.pre = [octave_start]
    n3.post = [octave_stop, dashes_stop, dashes_stop]
    out = write._chop([n0, n1, n2, n3], Fraction(2))
    assert out == [n0, n1]
    assert n1.pre == [pedal_start, octave_start, words_start]
    assert n1.post == [octave_stop, pedal_stop, dashes_stop]


def test_note_and_write_clamp_octaves_to_the_musicxml_range():
    E = write.Event
    for octave, expected in ((-3, "0"), (4, "4"), (12, "9")):
        meas = ET.Element("measure")
        write._note(meas, E(x=0, kind="note", typ="quarter", step="C", octave=octave), 1, 1, None)
        assert meas.findtext("note/pitch/octave") == expected
    for octave, expected in ((-1, "0"), (11, "9")):
        meas = ET.Element("measure")
        e = E(x=0, kind="note", typ="quarter", step="B", octave=octave, unpitched=True)
        write._note(meas, e, 1, 1, None)
        assert meas.findtext("note/unpitched/display-octave") == expected
    # End-to-end check: place noteheads inside the bar to build normally, then move cy far
    # off-staff so _safe_staff_pos preserves the extreme positions (abs(geom_pos) >= 18).
    dets = staff_row(100, [0, 200]) + [
        det("note_quarter", (50, 115, 60, 125)),
        det("note_quarter", (120, 115, 130, 125)),
    ]
    L = front.build(dets, 300, 300)
    tok = _tokens(L)
    notes = [s for s in L.syms if s.fam == "note"]
    notes[0].box = (50, -350, 60, -340)
    notes[1].box = (120, 580, 130, 590)
    tok[notes[0].i]["pos"]["v"] = 200
    tok[notes[1].i]["pos"]["v"] = -250
    root = ET.fromstring(write.write(_reading(L, tok)).split("\n", 2)[2])
    assert [el.text for el in root.findall(".//pitch/octave")] == ["9", "0"]


def _dist(onset, tup_none=0.6):
    beat = [0.0] * 16; frac = [0.0] * 48
    b = int(onset); f = round((onset - b) * 48)
    beat[b] = 0.9; frac[f] = 0.9
    for k in range(16):
        beat[k] += 0.1 / 16
    for k in range(48):
        frac[k] += 0.1 / 48
    tup = [tup_none, 1 - tup_none] + [0.0] * 6
    return {"beat": beat, "frac": frac, "tup": tup}


def test_rhythm_decoding_reads_unmarked_triplets_from_onsets():
    E = write.Event
    evs = [E(x=10 * k, kind="note", typ="eighth", dist=_dist(k / 3)) for k in range(6)]
    write._decode_rhythm(evs)
    assert [e.tup for e in evs[:-1]] == ["3/2"] * 5
    assert [round(e.onset, 3) for e in evs] == [round(k / 3, 3) for k in range(6)]


def test_rhythm_decoding_keeps_plain_eighths():
    E = write.Event
    evs = [E(x=10 * k, kind="note", typ="eighth", dist=_dist(k / 2, tup_none=0.4)) for k in range(4)]
    write._decode_rhythm(evs)
    assert [e.tup for e in evs[:-1]] == ["none"] * 3


def _tokens(L, clef=lambda s: "G2"):
    tok = {}
    for s in L.syms:
        real = {"p": 1.0, "det": 1.0, "ev": 0}
        if s.fam == "measure":
            tok[s.i] = {"real": real, "cls": {"v": "measure"}, "key": {"v": 0}, "time": {"v": "4/4"},
                        "clef": {"v": clef(s)}}
        elif s.fam == "grpSym":
            tok[s.i] = {"real": real, "cls": {"v": "grpSym_brace"}}
        else:
            tok[s.i] = {"real": real, "cls": {"v": "note_quarter"}, "dots": {"v": 0}, "pos": {"v": 0},
                        "voice": {"v": 1}, "tup": {"v": "none"}, "alter": {"v": 0}, "grace": {"v": "none"},
                        "chord": 0.0, "tie": 0.0}
    return tok


def test_a_keyboard_part_that_enters_late_declares_its_staves(monkeypatch):
    from copisteria import links
    monkeypatch.setattr(links, "load", lambda: None)
    # an a cappella opening (the voice alone), then the voice over the braced piano
    dets = staff_row(100, [0, 150, 300]) + \
        staff_row(400, [0, 100, 200, 300]) + staff_row(480, [0, 100, 200, 300]) + \
        staff_row(560, [0, 100, 200, 300]) + \
        [det("grpSym_brace", (0, 480, 8, 600)),
         det("note_quarter", (50, 115, 60, 125), staff_position=0),
         det("note_quarter", (50, 495, 60, 505), staff_position=0)]
    L = front.build(dets, 400, 700)
    assert [len(sy.staves) for sy in L.systems] == [1, 3]
    root = ET.fromstring(write.write(_reading(L, _tokens(L))).split("\n", 2)[2])
    voice, piano = root.findall("part")
    assert piano.find("measure").find("note") is None                 # the piano is silent in bar 1 ...
    assert piano.findtext("measure/attributes/staves") == "2"          # ... and says there that it has two staves


def _parts(L, tok):
    """Per part: its staves, and per bar whether it sounds."""
    root = ET.fromstring(write.write(_reading(L, tok)).split("\n", 2)[2])
    return [(p.findtext("measure/attributes/staves") or "1", [m.find("note/pitch") is not None for m in p.findall("measure")])
            for p in root.findall("part")]


def test_a_piano_introduction_is_written_into_the_piano(monkeypatch):
    from copisteria import links
    monkeypatch.setattr(links, "load", lambda: None)
    # a piano introduction (two braced staves), then the full system: a voice over the braced piano
    dets = staff_row(100, [0, 150, 300]) + staff_row(180, [0, 150, 300]) + \
        staff_row(400, [0, 100, 200, 300]) + staff_row(480, [0, 100, 200, 300]) + \
        staff_row(560, [0, 100, 200, 300]) + \
        [det("grpSym_brace", (0, 100, 8, 220)), det("grpSym_brace", (0, 480, 8, 600)),
         det("note_quarter", (50, 115, 60, 125), staff_position=0),       # the introduction's right hand
         det("note_quarter", (50, 415, 60, 425), staff_position=0)]       # the voice's first note
    L = front.build(dets, 400, 700)
    assert [len(sy.staves) for sy in L.systems] == [2, 3]
    voice, piano = _parts(L, _tokens(L))
    assert piano == ("2", [True, False, False, False, False])
    assert voice == ("1", [False, False, True, False, False])


def test_a_piano_introduction_without_its_brace_is_placed_by_its_clefs(monkeypatch):
    from copisteria import links
    monkeypatch.setattr(links, "load", lambda: None)
    dets = staff_row(100, [0, 150, 300]) + staff_row(180, [0, 150, 300]) + \
        staff_row(400, [0, 100, 200, 300]) + staff_row(480, [0, 100, 200, 300]) + \
        staff_row(560, [0, 100, 200, 300]) + \
        [det("grpSym_brace", (0, 480, 8, 600)),                            # the introduction's brace was missed
         det("note_quarter", (50, 115, 60, 125), staff_position=0)]
    L = front.build(dets, 400, 700)
    bass = lambda s: "F4" if s.box[1] in (180, 560) else "G2"            # noqa: E731  the piano's left hand
    voice, piano = _parts(L, _tokens(L, clef=bass))
    assert piano == ("2", [True, False, False, False, False]) and not any(voice[1])


def test_with_nothing_to_tell_a_system_is_counted_from_the_top(monkeypatch):
    from copisteria import links
    monkeypatch.setattr(links, "load", lambda: None)
    dets = staff_row(100, [0, 150, 300]) + staff_row(180, [0, 150, 300]) + \
        staff_row(400, [0, 100, 200, 300]) + staff_row(480, [0, 100, 200, 300]) + \
        staff_row(560, [0, 100, 200, 300]) + \
        [det("note_quarter", (50, 115, 60, 125), staff_position=0), det("note_quarter", (50, 195, 60, 205), staff_position=0)]
    L = front.build(dets, 400, 700)
    assert [len(sy.staves) for sy in L.systems] == [2, 3]
    first, second, third = _parts(L, _tokens(L))
    assert first[1][0] and second[1][0] and not third[1][0]


def test_near_white_noise_does_not_carry_a_staff_onto_its_brace():
    import numpy as np
    from PIL import Image

    from copisteria.vision.page.staves import find_staves
    page = np.full((200, 500), 255, np.uint8)
    for y in range(60, 110, 10):
        page[y, 60:460] = 0                          # the staff's lines, from x = 60
        page[y, 40:60] = 251                         # a JPEG's faint noise between them and the brace
    page[50:120, 36:40] = 0                          # the brace
    assert find_staves(Image.fromarray(page)).staves[0].x0 == 36            # 254: the noise is ink
    assert find_staves(Image.fromarray(page), paper_tol=front.STAFF_PAPER_TOL).staves[0].x0 == 60


def test_a_fullest_system_without_the_braced_pair_is_no_guide(monkeypatch):
    from copisteria import links
    monkeypatch.setattr(links, "load", lambda: None)
    # a piano page whose first grand staff was read as three staves (G, G, F, no brace); the next is a braced pair
    dets = staff_row(100, [0, 150, 300]) + staff_row(180, [0, 150, 300]) + staff_row(260, [0, 150, 300]) + \
        staff_row(500, [0, 100, 200, 300]) + staff_row(580, [0, 100, 200, 300]) + \
        [det("grpSym_brace", (0, 500, 8, 620)), det("note_quarter", (50, 515, 60, 525), staff_position=0),
         det("note_quarter", (50, 595, 60, 605), staff_position=0)]
    L = front.build(dets, 400, 800)
    assert [len(sy.staves) for sy in L.systems] == [3, 2]
    bass = lambda s: "F4" if s.box[1] in (260, 580) else "G2"            # noqa: E731
    parts = _parts(L, _tokens(L, clef=bass))
    assert [sounds[2] for _, sounds in parts] == [True, True, False]       # the pair keeps the top two places


def test_a_pale_one_pixel_line_is_evidence_a_grey_patch_is_not():
    import numpy as np
    levels = np.full((300, 400), 255, np.uint8)
    levels[40:60, 50:350] = 0                        # ink, so the page has a dark end
    a = front.Staff(bars=[], sp=4.5, y0=100, y1=118, x0=40, x1=380)
    b = front.Staff(bars=[], sp=4.5, y0=180, y1=198, x0=40, x1=380)
    line = levels.copy()
    line[100:199, 38] = 204                          # a small render's opening line: one pixel, grey
    patch = levels.copy()
    patch[100:199, 20:45] = 204                      # a stamp over the margin
    assert front._pale_line(line, 255, 0, a, b, 40) > 0.9
    assert front._pale_line(patch, 255, 0, a, b, 40) < 0.5


def test_a_pale_opening_line_joins_two_staves_and_a_white_gap_does_not():
    import numpy as np
    from PIL import Image
    page = np.full((360, 620), 255, np.uint8)
    for top in (100, 220):                           # a voice's staff and, below it, the piano's top staff
        for y in range(top, top + 50, 10):
            page[y, 60:560] = 0
        for x in (60, 310, 559):
            page[top:top + 41, x] = 0                # bar lines on each staff, none through the gap
    dets = staff_row(100, [60, 310, 560]) + staff_row(220, [60, 310, 560])
    white = front.build(dets, 620, 360, image=Image.fromarray(page))
    page[100:261, 58] = 204                          # the system's opening line, one pixel, too pale for the mask
    pale = front.build(dets, 620, 360, image=Image.fromarray(page))
    assert [len(sy.staves) for sy in white.systems] == [1, 1]
    assert [len(sy.staves) for sy in pale.systems] == [2]


def test_a_mid_bar_clef_change_does_not_re_clef_notes_before_it():
    dets = staff_row(100, [0, 150, 300]) + [
        det("note_quarter", (70, 115, 80, 125), staff_position=0),
        det("note_quarter", (170, 115, 180, 125), staff_position=0),
        det("clef_G2", (205, 100, 215, 140)),
        det("note_quarter", (245, 115, 255, 125), staff_position=0),
    ]
    L = front.build(dets, 400, 300)
    tok = _tokens(L, clef=lambda s: "G2" if s.box[0] >= 150 else "F4")
    for s in L.syms:
        if s.fam == "clef":
            tok[s.i] = {"real": {"p": 1.0, "det": 1.0, "ev": 0}, "cls": {"v": "clef_G2"}}
    root = ET.fromstring(write.write(_reading(L, tok)).split("\n", 2)[2])
    m2 = root.findall("part/measure")[1]
    assert [(p.findtext("step"), p.findtext("octave")) for p in m2.findall("note/pitch")] == [
        ("D", "3"), ("B", "4")
    ]
    clefs = m2.findall(".//clef")
    assert len(clefs) == 1 and (clefs[0].findtext("sign"), clefs[0].findtext("line")) == ("G", "2")
    tags = [el.tag for el in m2]
    assert tags.index("note") < tags.index("attributes")


def test_cross_voice_spanners_and_slurs_keep_start_before_stop():
    import numpy as np
    # one 4/4 bar: voice 2 opens slightly left (x=40) and ends at x=200; voice 1 spans x=46..160
    notes = ((40, 2, "note_half", 120), (46, 1, "note_half", 110),
             (160, 1, "note_half", 110), (200, 2, "note_half", 120))
    dets = staff_row(100, [0, 260]) + [det("meterSig_4_4", (10, 100, 20, 140))] + \
        [det(cls, (x - 5, y - 5, x + 5, y + 5), staff_position=0) for x, _, cls, y in notes] + \
        [det("pedal", (35, 148, 165, 160)),
         det("octave_8a", (35, 85, 165, 97)),
         det("curve", (40, 102, 160, 108))]
    L = front.build(dets, 300, 220)
    real = {"real": {"p": 1.0, "det": 1.0, "ev": 0}}
    tok = {}
    voices = {round(x): v for x, v, _, _ in notes}
    for s in L.syms:
        if s.fam == "measure":
            tok[s.i] = {**real, "cls": {"v": "measure"}, "key": {"v": 0}, "time": {"v": "4/4"}, "clef": {"v": "G2"}}
        elif s.fam == "meterSig":
            tok[s.i] = {**real, "cls": {"v": "meterSig_4_4"}}
        elif s.cls in ("pedal", "octave_8a", "curve"):
            tok[s.i] = {**real, "cls": {"v": s.cls}}
        else:
            tok[s.i] = {**real, "cls": {"v": "note_half"}, "dots": {"v": 0}, "pos": {"v": 0},
                        "voice": {"v": voices[round(s.cx)]}, "tup": {"v": "none"}, "alter": {"v": 0},
                        "grace": {"v": "none"}, "chord": 0.0, "tie": 0.0}
    page = np.full((220, 300), 255, np.uint8)
    for dx in range(72, 162, 12):                     # dashes after "cresc." from x=35..65 past voice 1 at x=160
        page[149:151, dx:dx + 6] = 0
    texts = [{"role": "dir", "text": "cresc.", "xyxy": [35, 142, 65, 154]}]
    root = ET.fromstring(write.write(_reading(L, tok), texts=texts, image=page).split("\n", 2)[2])
    meas = root.find(".//measure")
    pedals = [el.get("type") for el in meas.findall(".//pedal")]
    octs = [el.get("type") for el in meas.findall(".//octave-shift")]
    dashes = [el.get("type") for el in meas.findall(".//dashes")]
    slurs = [el.get("type") for el in meas.findall(".//slur")]
    assert pedals == ["start", "stop"]
    assert octs == ["down", "stop"]
    assert dashes == ["start", "stop"]
    assert slurs == ["start", "stop"]
    # stops placed in dirs must sit after voice 1's second note (x=160), not before it
    children = list(meas)
    v1_last = max(i for i, ch in enumerate(children) if ch.tag == "note" and ch.findtext("voice") == "1")
    assert next(i for i, ch in enumerate(children) if ch.find(".//pedal[@type='stop']") is not None) > v1_last
    assert next(i for i, ch in enumerate(children) if ch.find(".//octave-shift[@type='stop']") is not None) > v1_last
    assert next(i for i, ch in enumerate(children) if ch.find(".//dashes[@type='stop']") is not None) > v1_last
    assert all(el.findtext("voice") == "1" for el in meas.findall("note") if el.find(".//slur") is not None)


def test_same_voice_pedal_in_voice_two_is_not_collapsed_to_bar_end():
    # voice 1 holds a whole note while voice 2 moves in quarters under a pedal on beats 3-4
    dets = staff_row(100, [0, 260]) + [det("meterSig_4_4", (10, 100, 20, 140)),
                                       det("note_whole", (40, 110, 50, 120), staff_position=0)] + \
        [det("note_quarter", (x - 5, 125, x + 5, 135), staff_position=0) for x in (40, 90, 140, 190)] + \
        [det("pedal", (135, 148, 195, 160))]
    L = front.build(dets, 300, 200)
    real = {"real": {"p": 1.0, "det": 1.0, "ev": 0}}
    tok = {}
    for s in L.syms:
        if s.fam == "measure":
            tok[s.i] = {**real, "cls": {"v": "measure"}, "key": {"v": 0}, "time": {"v": "4/4"}, "clef": {"v": "G2"}}
        elif s.fam == "meterSig":
            tok[s.i] = {**real, "cls": {"v": "meterSig_4_4"}}
        elif s.cls == "pedal":
            tok[s.i] = {**real, "cls": {"v": "pedal"}}
        else:
            whole = s.cls == "note_whole"
            tok[s.i] = {**real, "cls": {"v": s.cls}, "dots": {"v": 0}, "pos": {"v": 0},
                        "voice": {"v": 1 if whole else 2}, "tup": {"v": "none"}, "alter": {"v": 0},
                        "grace": {"v": "none"}, "chord": 0.0, "tie": 0.0}
    meas = ET.fromstring(write.write(_reading(L, tok)).split("\n", 2)[2]).find(".//measure")
    children = list(meas)
    p_start = next(i for i, ch in enumerate(children) if ch.find(".//pedal[@type='start']") is not None)
    p_stop = next(i for i, ch in enumerate(children) if ch.find(".//pedal[@type='stop']") is not None)
    notes_between = [ch for ch in children[p_start:p_stop] if ch.tag == "note"]
    assert len(notes_between) == 2 and all(n.findtext("voice") == "2" for n in notes_between)


def _fake_staff_map(tops, sp=10.0, x0=0, x1=400):
    import numpy as np
    from copisteria.vision.page.staves import Line, Staff, StaffMap
    return StaffMap(
        staves=[Staff([Line(y=t + k * sp, x0=x0, x1=x1, thickness=1, score=0.9) for k in range(5)]) for t in tops],
        lines=[],
        profile=np.zeros(1),
        ink_threshold=0,
        cover_threshold=0.0,
    )


def test_ink_staves_counts_only_bar_matched_staves_against_coverage(monkeypatch):
    import numpy as np
    from copisteria.vision.page import staves as stave_mod
    dets = staff_row(100, [0, 150, 300]) + staff_row(200, [0, 150, 300]) + staff_row(300, [0, 150, 300])
    syms = front.merge(dets)
    monkeypatch.setattr(stave_mod, "find_staves", lambda _im: _fake_staff_map([100, 200, 10, 420]))
    assert front._ink_staves_from(np.full((500, 400), 255, np.uint8), np.zeros((500, 400), np.uint8), syms) is None


def test_unclaimed_measure_row_replaces_overlapping_empty_ink_staff(monkeypatch):
    import numpy as np
    from copisteria.vision.page import staves as stave_mod
    ys = [100, 200, 300, 400, 500]
    dets = [d for y in ys for d in staff_row(y, [0, 150, 300])]
    syms = front.merge(dets)
    monkeypatch.setattr(stave_mod, "find_staves", lambda _im: _fake_staff_map([100, 200, 300, 400, 525]))
    out = front._ink_staves_from(np.full((600, 400), 255, np.uint8), np.zeros((600, 400), np.uint8), syms)
    assert out is not None and len(out) == 5 and all(st.bars for st in out)


def _span_bar(*extra):
    """One 4/4 bar of four quarter Bs with the given extra detections (spanners / pedal / octave)."""
    xs = (50, 110, 170, 230)
    dets = staff_row(100, [0, 260]) + [det("meterSig_4_4", (10, 100, 20, 140))]
    dets += [det("note_quarter", (x - 5, 115, x + 5, 125), staff_position=0) for x in xs]
    dets += list(extra)
    L = front.build(dets, 400, 300)
    real = {"real": {"p": 1.0, "det": 1.0, "ev": 0}}
    tok = {}
    for s in L.syms:
        if s.fam == "measure":
            tok[s.i] = {**real, "cls": {"v": "measure"}, "key": {"v": 0}, "time": {"v": "4/4"}, "clef": {"v": "G2"}}
        elif s.fam == "meterSig":
            tok[s.i] = {**real, "cls": {"v": "meterSig_4_4"}}
        elif s.fam in ("octave", "pedal"):
            tok[s.i] = {**real, "cls": {"v": s.cls}}
        else:
            tok[s.i] = {**real, "cls": {"v": "note_quarter"}, "dots": {"v": 0}, "pos": {"v": 0},
                        "voice": {"v": 1}, "tup": {"v": "none"}, "alter": {"v": 0},
                        "grace": {"v": "none"}, "chord": 0.0, "tie": 0.0}
    return L, tok


def _measure_xml(L, tok, texts=None):
    return ET.fromstring(write.write(_reading(L, tok), texts=texts).split("\n", 2)[2]).find(".//measure")


def test_octave_below_staff_starting_at_pedal_is_ignored():
    # Issue #12: the detector read the pedal line below the staff as an 8vb line starting at "Ped."
    L, tok = _span_bar(det("pedal", (40, 146, 52, 158)),
                       det("octave_8b", (40, 145, 220, 157)))
    meas = _measure_xml(L, tok)
    assert meas.findall(".//octave-shift") == []
    assert [el.get("type") for el in meas.findall(".//pedal")] == ["start", "stop"]
    assert [n.findtext("pitch/octave") for n in meas.findall("note")] == ["4", "4", "4", "4"]


def test_octave_below_staff_overlapping_a_later_pedal_is_kept():
    L, tok = _span_bar(det("octave_8b", (10, 145, 230, 157)),
                       det("pedal", (162, 146, 176, 158)))
    meas = _measure_xml(L, tok)
    assert [el.get("type") for el in meas.findall(".//octave-shift")] == ["up", "stop"]
    assert [n.findtext("pitch/octave") for n in meas.findall("note")] == ["3", "3", "3", "3"]
    assert [el.get("type") for el in meas.findall(".//pedal")] == ["start", "stop"]


def test_octave_aligned_with_cresc_word_is_ignored():
    L, tok = _span_bar(det("octave_8a", (65, 80, 220, 92)))
    texts = [{"role": "dir", "text": "cresc.", "xyxy": [35, 82, 65, 94]}]
    meas = _measure_xml(L, tok, texts=texts)
    assert meas.findall(".//octave-shift") == []
    assert [n.findtext("pitch/octave") for n in meas.findall("note")] == ["4", "4", "4", "4"]


def test_classical_ped_pair_merges_but_wide_bracket_stays():
    # Ped. (w=2.4 sp) + * (w=1.4 sp) at the same height merge into one span over notes 1-2
    L, tok = _span_bar(det("pedal", (48, 146, 72, 158)),
                       det("pedal", (120, 147, 134, 159)))
    meas = _measure_xml(L, tok)
    assert [el.get("type") for el in meas.findall(".//pedal")] == ["start", "stop"]
    children = list(meas)
    p_stop = next(i for i, ch in enumerate(children) if ch.find(".//pedal[@type='stop']") is not None)
    notes_before_stop = [ch for ch in children[:p_stop] if ch.tag == "note"]
    assert len(notes_before_stop) == 2
    # a wide bracket-style pedal box (w=6 sp) is left alone, not paired with a later lone "*"
    L, tok = _span_bar(det("pedal", (40, 146, 100, 158)),
                       det("pedal", (220, 146, 234, 158)))
    meas = _measure_xml(L, tok)
    assert [el.get("type") for el in meas.findall(".//pedal")] == ["start", "stop", "start", "stop"]


def test_overlapping_duplicate_pedal_and_octave_boxes_are_deduplicated():
    # two overlapping pedal readings (IoU < 0.5, so both survive front.merge) merge into one span
    L, tok = _span_bar(det("pedal", (40, 146, 150, 158)),
                       det("pedal", (100, 146, 180, 158)))
    meas = _measure_xml(L, tok)
    assert [el.get("type") for el in meas.findall(".//pedal")] == ["start", "stop"]
    # two overlapping 8va readings merge, so notes are shifted one octave (not two)
    L, tok = _span_bar(det("octave_8a", (40, 80, 150, 92)),
                       det("octave_8a", (100, 80, 180, 92)))
    meas = _measure_xml(L, tok)
    assert [el.get("type") for el in meas.findall(".//octave-shift")] == ["down", "stop"]
    assert [n.findtext("pitch/octave") for n in meas.findall("note")] == ["5", "5", "5", "4"]


def test_outlier_staff_position_falls_back_to_geometry():
    st = front.Staff(bars=[], sp=10.0, y0=100, y1=140, x0=0, x1=100)   # mid = 120
    assert write._safe_staff_pos(28, st.mid, st) == 0
    assert write._safe_staff_pos(28, st.mid - 15, st) == 3              # above the middle line is positive
    assert write._safe_staff_pos(10, st.mid, st) == 10                  # a plausible reading is untouched
    dets = staff_row(100, [0, 200]) + [det("note_quarter", (50, 115, 60, 125), staff_position=0)]
    L = front.build(dets, 300, 300)
    tok = _tokens(L)
    note = next(s for s in L.syms if s.fam == "note")
    tok[note.i]["pos"] = {"v": 28}
    root = ET.fromstring(write.write(_reading(L, tok)).split("\n", 2)[2])
    p = root.find(".//note/pitch")
    assert (p.findtext("step"), p.findtext("octave")) == ("B", "4")


def test_shared_head_emits_in_both_voices_of_a_two_voice_bar():
    dets = staff_row(100, [0, 200]) + [
        det("note_quarter", (45, 115, 55, 125), staff_position=0, stem_dir="both"),
        det("note_quarter", (95, 115, 105, 125), staff_position=0, stem_dir="up"),
    ]
    L = front.build(dets, 300, 300)
    tok = _tokens(L)
    for s in L.syms:
        if s.fam == "note" and s.cx > 75:
            tok[s.i]["voice"] = {"v": 2}
    rd = _reading(L, tok)
    evs, _, _ = write._events(rd, 0, 0, "G2", 0, [])
    shared = [e for e in evs if e.kind == "note" and abs(e.x - 50) < 1]
    assert {(e.voice, e.stem, e.copied) for e in shared} == {(1, "up", False), (2, "down", True)}
    root = ET.fromstring(write.write(rd).split("\n", 2)[2])
    got = [(n.findtext("voice"), n.findtext("stem")) for n in root.findall(".//note") if n.find("pitch") is not None]
    assert got.count(("1", "up")) == 1 and got.count(("2", "down")) == 1 and got.count(("2", "up")) == 1
    assert len(got) == 3


def test_shared_head_does_not_invent_voice_two_in_a_single_voice_bar():
    dets = staff_row(100, [0, 200]) + [
        det("note_quarter", (50, 115, 60, 125), staff_position=0, stem_dir="both"),
    ]
    L = front.build(dets, 300, 300)
    tok = _tokens(L)
    root = ET.fromstring(write.write(_reading(L, tok)).split("\n", 2)[2])
    pitched = [n for n in root.findall(".//note") if n.find("pitch") is not None]
    assert len(pitched) == 1
    assert {n.findtext("voice") for n in root.findall(".//note")} == {"1"}
    assert pitched[0].find("stem") is None


def test_shared_chord_note_does_not_attach_to_unrelated_voice_two_note():
    E = write.Event
    events = [
        E(x=20, kind="note", typ="quarter", voice=2, si=1, onset=0.0),
        E(x=80, kind="note", typ="quarter", voice=1, si=2, chord=False, onset=1.0),
        E(x=80, kind="note", typ="quarter", voice=1, si=3, chord=True, onset=1.0),
    ]
    out = write._expand_shared_heads(events, {3}, sp=10.0)
    copies = [e for e in out if e.copied]
    assert len(copies) == 1 and copies[0].voice == 2 and copies[0].chord is False


def _uncertain_syncopated_dist():
    """A note whose own onset peak is 0.75, 1.07 nats ahead of 1.0 and 1.02 ahead of 0.0, onset_p 0.25."""
    beat = [0.05 / 14] * 16
    beat[0], beat[1] = 0.5, 0.475
    frac = [0.32 / 46] * 48
    frac[0], frac[36] = 0.18, 0.5
    return {"beat": beat, "frac": frac, "tup": [0.6, 0.4] + [0.0] * 6}


def test_cross_staff_anchor_pulls_uncertain_onset_into_alignment():
    E = write.Event

    def bar():
        return [E(x=10, kind="note", typ="eighth", dist=_dist(0.0)),
                E(x=100, kind="note", typ="eighth", dist=_uncertain_syncopated_dist(), onset_p=0.25)]

    evs = bar()
    write._decode_rhythm(evs)
    assert round(evs[1].onset, 3) == 0.75
    anchored = bar()
    write._decode_rhythm(anchored, anchors=[(1, 1, 105.0, 48, 0.9, 999)], staff=0, sp=10.0)
    assert round(anchored[1].onset, 3) == 1.0


def test_confident_syncopation_is_not_overridden_by_anchor():
    E = write.Event
    evs = [E(x=10, kind="note", typ="eighth", dist=_dist(0.0)),
           E(x=100, kind="note", typ="eighth", dist=_uncertain_syncopated_dist(), onset_p=0.9)]
    write._decode_rhythm(evs, anchors=[(1, 1, 105.0, 48, 0.9, 999)], staff=0, sp=10.0)
    assert round(evs[1].onset, 3) == 0.75


def test_joint_rhythm_flag_off_falls_back_to_independent_decode(monkeypatch):
    from copisteria import links
    monkeypatch.setattr(links, "load", lambda: None)
    dets = staff_row(100, [0, 150, 300]) + staff_row(180, [0, 150, 300]) + [
        det("note_quarter", (25, 115, 35, 125), staff_position=0),
        det("note_eighth", (95, 115, 105, 125), staff_position=0),
        det("note_eighth", (25, 195, 35, 205), staff_position=0),
        det("note_eighth", (95, 195, 105, 205), staff_position=0),
    ]
    L = front.build(dets, 300, 300)
    assert [sy.staves for sy in L.systems] == [[0, 1]]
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
    rd = _reading(L, tok)
    from copisteria.scorepipe_fixes import FIX_FLAGS

    def forward_quarters(xml):
        root = ET.fromstring(xml.split("\n", 2)[2])
        part = root.findall("part")[1]
        div = int(part.findtext("measure/attributes/divisions"))
        fw = part.find("measure/forward")
        return Fraction(int(fw.findtext("duration")), div)

    monkeypatch.setitem(FIX_FLAGS, "joint_rhythm_dp", False)
    assert forward_quarters(write.write(rd)) == Fraction(1, 4)
    monkeypatch.setitem(FIX_FLAGS, "joint_rhythm_dp", True)
    assert forward_quarters(write.write(rd)) == Fraction(1, 2)

