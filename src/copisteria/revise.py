"""Structure from the readings: bar lines the detector missed, found because the music says a bar is there.

The front end cuts bars from what it sees -- a detected bar line, a stroke over the staff's height -- and on one
staff a stroke alone is not enough (a stem is one too). A bar line the detector missed then leaves one bar holding
two bars of music. Once the page is read, the readings say so: in such a bar the main voice's durations add up to
twice (or more) the meter in effect, and the running sum reaches exactly one bar between two notes, where a stroke
over the staff's full height stands that no note's stem explains. There the bar line is added, and the page is read
again with it (``read_revised``).

Cuts are recovered on both layout paths: ink-path pages (``Layout.ink=True``, joint ink segmentation in
``front._segment``) and box-path pages (``Layout.ink=False``, measure-box bars in ``front._joint_bars`` /
``front._reconcile``). The ink mask always comes from the page image ``gray``, not from which path built the bars.
"""
from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction

OVERFULL = Fraction(7, 4)          # a voice holding this many bars of the meter is a candidate for a missed line
STROKE = 0.9                       # share of the staff's height a bar-line stroke covers


def _bar_len(time) -> Fraction | None:
    try:
        a, b = (int(v) for v in str(time).split("/"))
        return Fraction(4 * a, b)
    except (ValueError, ZeroDivisionError):
        return None


def _meter_at(L, tok) -> dict:
    """The meter in effect per (system, column), carried over the page."""
    time_at: dict = {}
    cur = None
    for n, sy in enumerate(L.systems):
        ncol = 1 + max((max(c) for c in sy.columns if c), default=0)
        for col in range(ncol):
            for pos, k in enumerate(sy.staves):
                st = L.staves[k]
                for j, i in enumerate(st.bars):
                    if sy.columns[pos][j] == col and i in tok and tok[i].get("time", {}).get("v") not in (None, "other"):
                        cur = tok[i]["time"]["v"]
            time_at[(n, col)] = cur
    return time_at


def _bar_events(L, tok):
    """(events, heads) keyed by (staff, bar): per-voice (cx, box, duration, onset) and note-head boxes."""
    from .write import _duration, _type_of
    events: dict = defaultdict(lambda: defaultdict(list))
    heads: dict = defaultdict(list)
    for s in L.syms:
        if s.staff < 0 or s.bar < 0 or s.i not in tok or tok[s.i]["real"]["p"] < 0.5:
            continue
        r = tok[s.i]
        c = r["cls"]["v"]
        fam = c.split("_", 1)[0]
        if fam not in ("note", "rest"):
            continue
        if fam == "note":
            heads[(s.staff, s.bar)].append(s.box)
            if r.get("chord", 0) > 0.5 or r.get("grace", {}).get("v", "none") != "none":
                continue
        d = _duration(_type_of(c), r["dots"]["v"], r["tup"]["v"])
        events[(s.staff, s.bar)][r["voice"]["v"]].append((s.cx, s.box, d, r.get("onset")))
    for by_voice in events.values():
        for es in by_voice.values():
            es.sort(key=lambda e: e[0])
    return events, heads


def missed_bar_lines(rd, gray) -> dict:
    """{top staff of a system: [x of each bar line to add]} (legacy ink-path recovery)."""
    import numpy as np

    from . import front
    L = rd.layout
    if not L.ink or gray is None:
        return {}
    mask = front.ink_mask(np.asarray(gray))
    tok = rd.tok
    time_at = _meter_at(L, tok)
    events, heads = _bar_events(L, tok)
    out: dict = defaultdict(list)
    for n, sy in enumerate(L.systems):
        S = [L.staves[k] for k in sy.staves]
        for pos, k in enumerate(sy.staves):
            st = L.staves[k]
            sp = st.sp
            for j, bi in enumerate(st.bars):
                blen = _bar_len(time_at.get((n, sy.columns[pos][j])))
                if not blen:
                    continue
                bar_events = events.get((k, j)) or {}
                bar_heads = heads.get((k, j), [])
                for es in bar_events.values():
                    if sum(e[2] for e in es) < OVERFULL * blen:
                        continue
                    cum = Fraction(0)
                    for a, b in zip(es, es[1:]):
                        cum += a[2]
                        if cum % blen:
                            continue
                        # the running sum fills a whole number of bars here: a stroke over the staff's height between
                        # the two notes, clear of every note head's column (a stem stands next to its head)
                        lo, hi = int(a[1][2]), int(b[1][0])
                        xs = [x for x in range(lo, hi + 1)
                              if front._ink_run(mask, x, st.y0 + 1, st.y1 - 1, reach=1) >= STROKE
                              and not any(h[0] - 0.4 * sp <= x <= h[2] + 0.4 * sp for h in bar_heads)]
                        if not xs:
                            continue
                        x = sorted(xs)[len(xs) // 2]
                        others = [o for o in S if o is not st]
                        if not others or sum(front._ink_run(mask, x, o.y0 + 1, o.y1 - 1, reach=2) >= STROKE
                                             for o in others) >= len(others) / 2:
                            out[sy.staves[0]].append(float(x))
    return {k: sorted(set(v)) for k, v in out.items()}


NEAR_MULT_TOL = Fraction(1, 4)     # fractions of a quarter a running duration may miss a bar multiple by
WRAP_JUMP = 0.75                   # an onset falling back this far in one voice is a new measure's start
STROKE_SOFT = 0.8                  # a second stroke this full backs a detected bar line across a system


def _near_multiple(cum: Fraction, blen: Fraction, tol: Fraction) -> bool:
    if cum <= 0:
        return False
    if cum % blen == 0:
        return True
    k = round(cum / blen)
    return k >= 1 and abs(cum - k * blen) <= tol


def _accept_cut(x: float, mask, lines, S, sp: float) -> bool:
    """Whether the ink/detector evidence at x supports a bar line across the system's staves."""
    from . import front
    n = len(S)
    strokes = 0
    soft = 0
    for st in S:
        r = front._ink_run(mask, x, st.y0 + 1, st.y1 - 1, reach=2)
        if r >= STROKE:
            strokes += 1
        if r >= STROKE_SOFT:
            soft += 1
    firm = 0.0
    for b in lines:
        if abs(b.cx - x) <= 1.5 * sp and any(st.y0 - sp <= b.cy <= st.y1 + sp for st in S):
            firm = max(firm, float(b.p))
    if n == 1:
        return strokes >= 1 or firm >= 0.85
    if strokes >= 1 + n // 2:
        return True
    # a detected bar line on one staff backed by ink strokes over most of the system's staves
    return firm >= 0.85 and soft >= max(2, int(math.ceil(0.75 * n)))


def _wrap_ranges(es: list, blen: Fraction) -> list[tuple[int, int]]:
    """x gaps where a voice's onset jumps back to the start of a new measure."""
    ranges: list[tuple[int, int]] = []
    prev_on = None
    prev_e = None
    for e in es:
        on = e[3]
        if prev_on is not None and on is not None and prev_e is not None:
            if prev_on - on >= WRAP_JUMP and prev_on >= 0.5 * float(blen) and on <= 0.5 * float(blen):
                lo, hi = int(prev_e[1][2]), int(e[1][0])
                if hi >= lo:
                    ranges.append((lo, hi))
        if on is not None:
            prev_on, prev_e = on, e
    return ranges


def revised_bar_lines(rd, gray) -> dict:
    """Conservative missed bar-line recovery, per system top staff index.

    Works for both ink-path (``Layout.ink=True``) and box-path (``Layout.ink=False``)
    layouts: the readings identify overfull bars / onset wraps and the page image supplies
    the stroke evidence.  Returns ``{top staff index: [x of each cut to add]}``.
    """
    import numpy as np

    from . import front
    L = rd.layout
    if gray is None:
        return {}
    tok = rd.tok
    mask = front.ink_mask(np.asarray(gray))
    time_at = _meter_at(L, tok)
    events, heads = _bar_events(L, tok)
    lines_lo = [s for s in L.syms if s.fam == "barLine" and s.p >= 0.3]
    lines_hi = [s for s in L.syms if s.fam == "barLine" and s.p >= 0.5]
    W = mask.shape[1]
    cuts_out: dict = defaultdict(list)
    over_cols: set = set()
    # a continuation page that prints no meter: the bar length the page's own bars mostly add up to
    raw_mx: list[Fraction] = []
    for (k, j), evs in events.items():
        if evs:
            raw_mx.append(max(sum(e[2] for e in es) for es in evs.values()))
    counts: dict = defaultdict(int)
    for mx in raw_mx:
        if mx > 0:
            counts[mx] += 1
    default_blen = max(counts, key=lambda v: (counts[v], v)) if counts else Fraction(4)
    for n, sy in enumerate(L.systems):
        for pos, k in enumerate(sy.staves):
            st = L.staves[k]
            for j in range(len(st.bars)):
                col = sy.columns[pos][j]
                blen = _bar_len(time_at.get((n, col))) or default_blen
                evs = events.get((k, j))
                if not blen or not evs:
                    continue
                mx = max(sum(e[2] for e in es) for es in evs.values())
                if mx >= OVERFULL * blen:
                    over_cols.add((n, col))

    for n, sy in enumerate(L.systems):
        S = [L.staves[k] for k in sy.staves]
        sp = sum(st.sp for st in S) / len(S)
        existing = []
        for st in S:
            for j in range(len(st.bars) - 1):
                existing.append(L.syms[st.bars[j]].box[2])
        sys_cand: list[tuple[float, float]] = []     # (x, priority)
        for pos, k in enumerate(sy.staves):
            st = L.staves[k]
            for j, bi in enumerate(st.bars):
                col = sy.columns[pos][j]
                blen = _bar_len(time_at.get((n, col))) or default_blen
                evs = events.get((k, j))
                if not blen or not evs:
                    continue
                sums = {v: sum(e[2] for e in es) for v, es in evs.items()}
                mx = max(sums.values()) if sums else Fraction(0)
                over = mx >= OVERFULL * blen
                col_over = (n, col) in over_cols
                tol = min(NEAR_MULT_TOL, blen / 8)
                ranges: list[tuple[int, int]] = []
                points: list[float] = []
                if over or mx >= Fraction(5, 4) * blen:
                    for v, es in evs.items():
                        es = sorted(es, key=lambda e: e[0])
                        if over and sums.get(v, Fraction(0)) >= OVERFULL * blen:
                            cum = Fraction(0)
                            for a, b in zip(es, es[1:]):
                                cum += a[2]
                                if _near_multiple(cum, blen, tol):
                                    lo, hi = int(a[1][2]), int(b[1][0])
                                    if hi >= lo:
                                        ranges.append((lo, hi))
                        ranges.extend(_wrap_ranges(es, blen))
                if over or col_over:
                    bx0, _, bx1, _ = L.syms[bi].box
                    for b in lines_hi:
                        if st.y0 - sp <= b.cy <= st.y1 + sp and bx0 + 2 * sp < b.cx < bx1 - 2 * sp \
                                and not any(abs(b.cx - ex) <= 1.0 * sp for ex in existing):
                            points.append(float(b.cx))
                if not ranges and not points:
                    continue
                bar_heads = heads.get((k, j), [])
                for lo, hi in ranges:
                    lo = max(0, lo)
                    hi = min(W - 1, hi)
                    if hi < lo:
                        continue
                    xs = [x for x in range(lo, hi + 1)
                          if front._ink_run(mask, x, st.y0 + 1, st.y1 - 1, reach=1) >= STROKE
                          and not any(h[0] - 0.4 * sp <= x <= h[2] + 0.4 * sp for h in bar_heads)]
                    if not xs:
                        continue
                    x = sorted(xs)[len(xs) // 2]
                    if _accept_cut(x, mask, lines_lo, S, sp):
                        sys_cand.append((float(x), 1.0))
                for x in points:
                    if _accept_cut(x, mask, lines_lo, S, sp):
                        sys_cand.append((float(x), 0.8))
        # cluster candidate cuts within a system
        sys_cand.sort()
        chosen: list[float] = []
        for x, _ in sys_cand:
            if chosen and x - chosen[-1] <= 1.0 * sp:
                continue
            if any(abs(x - ex) <= 1.0 * sp for ex in existing):
                continue
            chosen.append(x)
        if chosen:
            cuts_out[sy.staves[0]] = chosen
    return {k: sorted(set(v)) for k, v in cuts_out.items() if v}


def read_revised(dets, width, height, model, device="cpu", attention=True, image=None, **kw):
    """read.read, then again with the bar lines the first reading shows were missed (if any)."""
    from . import read
    from .scorepipe_fixes import enabled

    rd = read.read(dets, width, height, model, device=device, attention=attention, image=image, **kw)
    if enabled("barline_revision_v2"):
        cuts = revised_bar_lines(rd, image)
    else:
        cuts = missed_bar_lines(rd, image)
    if cuts:
        rd = read.read(dets, width, height, model, device=device, attention=attention, image=image,
                       cuts=cuts, **kw)
        rd.revised = cuts
    return _apply_fork_reading_fixes(rd, image)


def _apply_fork_reading_fixes(rd, image):
    """Apply the portable scorepipe reading hooks; gated per feature group for A/B runs."""
    from .scorepipe_fixes import enabled

    if enabled("inside_staff_positions"):
        from .scorepipe_fixes.assign import fix_inside_staff_positions

        fix_inside_staff_positions(rd)

    fast_run_measures: set[int] = set()
    if enabled("fast_runs"):
        from .scorepipe_fixes.fast_runs import normalize_fast_beamed_runs

        normalize_fast_beamed_runs(rd, image, touched_measures=fast_run_measures)
    tremolos = []
    if enabled("tremolos"):
        from .scorepipe_fixes.tremolos import normalize_two_note_tremolos

        tremolos = normalize_two_note_tremolos(rd, image)
    incomplete_triplets = []
    if enabled("triplets"):
        from .scorepipe_fixes.triplets import normalize_beamed_triplets

        incomplete_triplets = normalize_beamed_triplets(rd, image)
    try:
        if fast_run_measures:
            rd._omr_fast_run_measures = fast_run_measures
        if tremolos:
            rd._omr_tremolos = tremolos
        if incomplete_triplets:
            rd._omr_incomplete_triplets = incomplete_triplets
    except AttributeError:
        pass
    return rd
