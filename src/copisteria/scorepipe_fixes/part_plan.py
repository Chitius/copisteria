"""Part-plan v2: robust staff recovery, grand-staff grouping and system alignment.

The front end's ink staff finder assumes crisp, complete staff lines.  On small synthetic
renders staff lines are faint or partly anti-aliased away and dense beams/ledger lines can
mimic a fifth staff; the measure-box fallback then drops silent staves or whole systems.
This module fits staffs from partial horizontal line evidence (requiring thin lines whose
horizontal extents agree and whose spacing matches the page's measure boxes), reconstructs
staves implied by a detected brace when the line finder missed one, and rejects near-touching
phantom staves built from beams or ledger lines.  The writer's part grouping and system
alignment then use vertical staff-body overlap instead of staff midpoints, so a group symbol
whose box is slightly shorter or taller than the staves it spans still covers them exactly.
"""
from __future__ import annotations

import numpy as np

BRACE_MIN_P = 0.15


def _box_space(syms):
    """The page's staff space suggested by the detector's wide measure boxes."""
    hs = []
    for s in syms:
        if s.fam != "measure" or s.p < 0.25:
            continue
        box = s.box
        h = float(box[3] - box[1])
        w = float(box[2] - box[0])
        if h > 1.0 and w >= 2.0 * h / 4.0:
            hs.append(h / 4.0)
    if not hs:
        return None
    hs.sort()
    return hs[len(hs) // 2]


def _line_rows(flat, sp_est):
    """Horizontal staff-line candidates from thin runs longer than 5 % of the page."""
    from ..vision.page.staves import close_gaps, long_run_profile

    paper = float(np.median(flat))
    ink = float(np.percentile(flat, 1))
    delta = max(4.0, 0.05 * max(1.0, paper - ink))
    ink_map = close_gaps((flat < paper - delta).astype(np.int8), 2)
    H, W = flat.shape
    cov, x0, x1 = long_run_profile(ink_map, max(8, int(0.05 * W)))
    p95 = float(np.percentile(cov, 95)) if cov.size else 0.0
    row_thr = max(0.08, 0.15 * p95)
    # scans blur a 1 px staff line over several rows; beams/dense runs are much thicker
    max_thick = max(2, int(round(0.9 * sp_est))) if sp_est else 3
    lines = []
    y = 0
    while y < H:
        if cov[y] < row_thr:
            y += 1
            continue
        a = y
        while y < H and cov[y] >= row_thr:
            y += 1
        b = y
        thickness = b - a
        if thickness > max_thick:
            continue
        wts = cov[a:b]
        total = float(wts.sum())
        if total <= 0:
            continue
        yc = float((np.arange(a, b) * wts).sum() / total)
        good = wts > 0
        lines.append({
            "y": yc,
            "thick": thickness,
            "x0": int(x0[a:b][good].min()),
            "x1": int(x1[a:b][good].max()),
            "score": float(wts.max()),
        })
    return lines


def _brace_bonus(top, bottom, sp, braces):
    """Prefer a staff whose edges agree with a detected brace's vertical extent."""
    bonus = 0.0
    for box in braces:
        if abs(top - box[1]) <= 1.1 * sp or abs(bottom - box[3]) <= 1.1 * sp:
            bonus += 1.5
    return bonus


def _fit_staffs(lines, sp_est, braces, page_h):
    """Arithmetic five-line grids matched to the detected horizontal line rows."""
    if len(lines) < 3 or not sp_est:
        return []
    ys = [l["y"] for l in lines]
    # candidate staff spaces from nearby line gaps (missing lines make 2s, 3s, 4s gaps)
    diffs = []
    for i in range(len(ys)):
        for j in range(i + 1, min(len(ys), i + 4)):
            diffs.append(ys[j] - ys[i])
    spaces = {sp_est}
    for d in diffs:
        for k in range(1, 5):
            s = d / k
            if 0.75 * sp_est <= s <= 1.3 * sp_est:
                spaces.add(s)
    cands = {}
    for sp in spaces:
        if sp <= 1.5:
            continue
        tol = 0.32 * sp
        tops = set()
        for y in ys:
            for k in range(5):
                tops.add(round((y - k * sp) * 2.0) / 2.0)
        for top in tops:
            matched = []
            used = set()
            for k in range(5):
                ideal = top + k * sp
                best = None
                bestd = tol
                for idx, y in enumerate(ys):
                    if idx in used:
                        continue
                    d = abs(y - ideal)
                    if d <= bestd:
                        bestd = d
                        best = idx
                if best is not None:
                    matched.append((k, best))
                    used.add(best)
            if len(matched) < 3:
                continue
            xs0 = [lines[i]["x0"] for _, i in matched]
            xs1 = [lines[i]["x1"] for _, i in matched]
            if max(xs0) - min(xs0) > 6.0 * sp or max(xs1) - min(xs1) > 6.0 * sp:
                continue
            # least-squares fit of the matched row centres to the five-line grid
            ks = np.array([k for k, _ in matched], float)
            yy = np.array([ys[i] for _, i in matched], float)
            b, a = np.polyfit(ks, yy, 1)
            if not (0.82 * sp <= b <= 1.2 * sp):
                continue
            top_fit, sp_fit = float(a), float(b)
            bottom_fit = top_fit + 4.0 * sp_fit
            if top_fit < -2.0 or bottom_fit > page_h + 2.0:
                continue
            sum_score = sum(lines[i]["score"] for _, i in matched)
            if sum_score / len(matched) < 0.18:
                continue  # ledger lines, beams or text noise, not five staff lines
            x0 = float(min(xs0))
            x1 = float(max(xs1))
            if x1 - x0 < max(10.0, 8.0 * sp_fit):
                continue
            score = len(matched) + sum_score + _brace_bonus(top_fit, bottom_fit, sp_fit, braces)
            key = (round(top_fit / 2.0), round(bottom_fit / 2.0))
            prev = cands.get(key)
            if prev is None or score > prev["score"]:
                cands[key] = {
                    "top": top_fit,
                    "bottom": bottom_fit,
                    "sp": sp_fit,
                    "x0": x0,
                    "x1": x1,
                    "matched": len(matched),
                    "score": score,
                    "sum_score": sum_score,
                }
    return sorted(cands.values(), key=lambda c: -c["score"])


def _support(syms, top, bottom, x0, x1, sp):
    """Whether a band that looks like a staff actually holds a staff-like symbol."""
    fams = {"note", "rest", "mRest", "multiRest", "mRpt", "multiRpt", "clef"}
    for s in syms:
        if s.p < 0.3:
            continue
        if not (x0 - sp <= s.cx <= x1 + sp):
            continue
        if not (top - 0.5 * sp <= s.cy <= bottom + 0.5 * sp):
            continue
        if s.fam in fams or s.fam == "measure":
            return True
    return False


def _select_staves(cands, page_h):
    """Greedy non-overlapping selection, rejecting near-touching phantom staffs."""
    accepted = []
    for c in cands:
        sp = c["sp"]
        if c["top"] < 0 or c["bottom"] > page_h:
            continue
        ok = True
        for a in accepted:
            asp = 0.5 * (sp + a["sp"])
            if c["top"] < a["bottom"] and a["top"] < c["bottom"]:
                ok = False
                break
            gap = max(c["top"] - a["bottom"], a["top"] - c["bottom"])
            if gap < 1.5 * asp:
                ok = False
                break
        if ok:
            accepted.append(c)
    return sorted(accepted, key=lambda c: c["top"])


def ink_staves_v2(front_mod, gray, syms):
    """Staves for the ink path, using partial-line fitting and brace completion.

    Returns a list of ``front.Staff`` (bars claimed from measure boxes, symbols validated)
    or ``None`` when the line evidence is unusable (the caller then takes the box path).
    """
    if gray is None or len(gray.shape) != 2:
        return None
    sp_est = _box_space(syms)
    if not sp_est:
        return None
    flat = front_mod.clean_page(gray)
    lines = _line_rows(flat, sp_est)
    if len(lines) < 3:
        return None
    braces = [tuple(float(v) for v in s.box) for s in syms
              if s.cls in ("grpSym_brace",) and s.fam == "grpSym" and s.p >= BRACE_MIN_P]
    cands = _fit_staffs(lines, sp_est, braces, gray.shape[0])
    if not cands:
        return None
    selected = _select_staves(cands, gray.shape[0])
    if not selected:
        return None
    staves = []
    for st in selected:
        staff = front_mod.Staff(bars=[], sp=max(1.0, float(st["sp"])), y0=float(st["top"]),
                                y1=float(st["bottom"]), x0=float(st["x0"]), x1=float(st["x1"]))
        staff._v2_score = float(st.get("score", 0.0))
        staves.append(staff)
    staves = complete_braced_v2(front_mod, staves, syms, page_h=gray.shape[0])
    # claim measure boxes as bars
    for s in syms:
        if s.fam != "measure" or s.p < front_mod.MEASURE_LOW_P:
            continue
        h = s.box[3] - s.box[1]
        ov = [min(s.box[3], st.y1) - max(s.box[1], st.y0) for st in staves]
        k = max(range(len(staves)), key=lambda j: ov[j])
        if ov[k] >= 0.5 * min(h, staves[k].y1 - staves[k].y0):
            staves[k].bars.append(s.i)
    # a staff with no measure box, no symbol and no brace support is not a staff
    notes = [s for s in syms if s.fam in ("note", "rest", "mRest", "multiRest", "mRpt", "multiRpt", "clef")
             and s.p >= 0.4]
    braced = []
    for st in staves:
        covered = any(tuple(float(v) for v in s.box)[1] <= st.y1 and
                      tuple(float(v) for v in s.box)[3] >= st.y0
                      for s in syms if s.cls == "grpSym_brace" and s.fam == "grpSym" and s.p >= BRACE_MIN_P)
        held = sum(1 for n in notes if st.y0 - st.sp <= n.cy <= st.y1 + st.sp and
                   st.x0 - st.sp <= n.cx <= st.x1 + st.sp)
        if st.bars or held >= 1 or covered:
            braced.append(st)
    staves = braced
    if not staves:
        return None
    for st in staves:
        st.bars.sort(key=lambda i: syms[i].cx)
    staves.sort(key=lambda st: st.mid)
    return staves


def _strong_measure(st, syms):
    count = 0
    for s in syms:
        if s.fam != "measure" or s.p < 0.5:
            continue
        if not (st.x0 - 2 * st.sp <= s.cx <= st.x1 + 2 * st.sp):
            continue
        ov = min(s.box[3], st.y1) - max(s.box[1], st.y0)
        if ov >= 0.5 * min(s.box[3] - s.box[1], st.y1 - st.y0):
            count += 1
    return count


def _musical_symbols(st, syms):
    fams = {"note", "rest", "mRest", "multiRest", "mRpt", "multiRpt", "clef"}
    count = 0
    for s in syms:
        if s.fam not in fams or s.p < 0.4:
            continue
        if not (st.x0 - st.sp <= s.cx <= st.x1 + st.sp):
            continue
        if not (st.y0 - 0.5 * st.sp <= s.cy <= st.y1 + 0.5 * st.sp):
            continue
        count += 1
    return count


def clean_staves_v2(front_mod, staves, syms, page_h=None):
    """Drop phantom fitted staves (beam stacks, ledger lines) and complete braced pairs.

    Staves without a ``_v2_score`` (legacy ``_ink_staves_from`` / ``restore_dropped_staves``)
    are kept as-is, so silent restored staves survive part_plan_v2.
    """
    if not staves:
        return staves
    info = []
    for st in staves:
        sm = _strong_measure(st, syms)
        ms = _musical_symbols(st, syms)
        info.append((st, sm, ms, getattr(st, "_v2_score", None)))
    # a fitted staff with no musical symbol and no confident measure box is a beam/annotation artifact;
    # legacy/restored staves (no _v2_score) are always preserved
    kept = [t for t in info if t[3] is None or t[1] > 0 or t[2] > 0 or t[3] >= 4.0]
    if not kept:
        kept = info
    out = [t[0] for t in kept]
    # a fitted staff with no confident measure box sitting almost on top of a supported staff is noise
    drop = set()
    for i, (a, sma, msa, sca) in enumerate(kept):
        if sca is None or sma > 0 or sca >= 4.0:
            continue
        for j, (b, smb, msb, scb) in enumerate(kept):
            if i == j:
                continue
            supported = smb > 0 or (scb is not None and scb >= 4.0)
            if not supported:
                continue
            sp = 0.5 * (a.sp + b.sp)
            if a.y1 <= b.y0:
                gap = b.y0 - a.y1
            elif b.y1 <= a.y0:
                gap = a.y0 - b.y1
            else:
                gap = -1.0
            if gap < 1.5 * sp:
                drop.add(id(a))
                break
    out = [st for st in out if id(st) not in drop]
    return complete_braced_v2(front_mod, out, syms, page_h=page_h)


def complete_braced_v2(front_mod, staves, syms, page_h=None):
    """Restore the other staff of a grand-staff brace when only one side was detected."""
    if not staves:
        return staves
    braces = [s for s in syms if s.cls == "grpSym_brace" and s.fam == "grpSym" and s.p >= BRACE_MIN_P]
    if not braces:
        return staves
    heights = sorted(st.y1 - st.y0 for st in staves)
    staff_h = heights[len(heights) // 2]
    out = list(staves)
    for b in braces:
        _, y0, _, y1 = (float(v) for v in b.box)
        if y1 - y0 < 1.3 * staff_h:
            continue
        inside = [st for st in out if st.y0 < y1 and st.y1 > y0]
        if len(inside) != 1:
            continue
        st = inside[0]
        sp = float(st.sp)
        near_top = abs(st.y0 - y0) <= 1.3 * sp
        near_bot = abs(st.y1 - y1) <= 1.3 * sp
        if near_top and not near_bot:
            top, bottom = y1 - staff_h, y1
        elif near_bot and not near_top:
            top, bottom = y0, y0 + staff_h
        else:
            continue
        if top < 0 or (page_h is not None and bottom > page_h):
            continue
        if any(top < o.y1 and o.y0 < bottom for o in out):
            continue
        if any(max(top - o.y1, o.y0 - bottom, 0.0) < 1.3 * sp and
               not (top < o.y1 and o.y0 < bottom) for o in out):
            continue
        if not _support(syms, top, bottom, float(st.x0), float(st.x1), sp):
            continue
        out.append(front_mod.Staff(bars=[], sp=sp, y0=top, y1=bottom, x0=float(st.x0), x1=float(st.x1)))
    out.sort(key=lambda s: s.mid)
    return out


def structural_defects(staves, syms):
    """Count structural faults: braces spanning fewer than two staves, near-touching phantom staves."""
    if not staves:
        return 1000
    faults = 0.0
    for b in syms:
        if b.cls != "grpSym_brace" or b.fam != "grpSym" or b.p < BRACE_MIN_P:
            continue
        y0, y1 = float(b.box[1]), float(b.box[3])
        count = sum(1 for st in staves if st.y0 < y1 and st.y1 > y0)
        if count < 2:
            faults += 2 - count
    for i, a in enumerate(staves):
        for b in staves[i + 1:]:
            sp = 0.5 * (a.sp + b.sp)
            gap = max(b.y0 - a.y1, a.y0 - b.y1)
            if 0 <= gap < 1.4 * sp:
                faults += 1
    return faults


def choose_staves_v2(front_mod, old, robust, syms, page_h=None, box=None):
    """Pick the better of the legacy ink set, the fitted v2 set and the measure-box path.

    Returning ``None`` keeps the front end's own measure-box path (``_staves`` + ``_fill_gaps``).
    """
    old_clean = clean_staves_v2(front_mod, old, syms, page_h=page_h) if old else None
    robust_clean = clean_staves_v2(front_mod, robust, syms, page_h=page_h) if robust else None
    if not old_clean and not robust_clean:
        return None
    # Prefer the legacy result unless the fitted ink staff set structurally repairs it
    # (a missed staff under a brace, or a phantom staff made of beams/ledger lines).
    if old_clean:
        base, kind = old_clean, "ink"
    elif box:
        base, kind = box, "box"
    else:
        return robust_clean
    base_defects = structural_defects(base, syms)
    rob_defects = structural_defects(robust_clean, syms) if robust_clean else 1e9
    if robust_clean and rob_defects < base_defects:
        return robust_clean
    if kind == "box":
        return None
    return base


def select_ink_staves(front_mod, old, syms, gray, box=None):
    """Run the fitted v2 staff finder only when the legacy result is structurally faulty.

    ``box`` may be a callable producing the measure-box staves lazily, so a clean page never
    pays for the O(M^2) box-row clustering.
    """
    page_h = gray.shape[0] if gray is not None and len(gray.shape) == 2 else None
    box_val = None
    if old:
        base = clean_staves_v2(front_mod, old, syms, page_h=page_h)
        if structural_defects(base, syms) == 0:
            return base
    else:
        if box is None:
            return None
        box_val = box() if callable(box) else box
        if structural_defects(box_val, syms) == 0:
            return None
    robust = ink_staves_v2(front_mod, gray, syms)
    return choose_staves_v2(front_mod, old, robust, syms, page_h=page_h, box=box_val)


# ------------------------------------------------------------------------- grouping / alignment

def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def symbol_positions(L, sy, box, margin_sp=0.25):
    """System-relative staff positions whose vertical body a group symbol box covers."""
    out = []
    for i, k in enumerate(sy.staves):
        st = L.staves[k]
        m = margin_sp * float(st.sp)
        if st.y0 <= float(box[3]) + m and st.y1 >= float(box[1]) - m:
            out.append(i)
    return out


def _best_braced_group(L, sy, box, positions):
    """The longest contiguous run of covered staff positions (best body overlap breaks ties)."""
    runs = []
    run = [positions[0]]
    for p in positions[1:]:
        if p == run[-1] + 1:
            run.append(p)
        else:
            runs.append(run)
            run = [p]
    runs.append(run)
    best = None
    for group in runs:
        if len(group) < 2:
            continue
        ov = sum(_overlap(L.staves[sy.staves[i]].y0, L.staves[sy.staves[i]].y1, box[1], box[3])
                 for i in group)
        if best is None or (len(group), ov) > best[0]:
            best = ((len(group), ov), group)
    return None if best is None else best[1]


def braced_groups(L, sy, braces, real_p=None):
    """Disjoint consecutive staff-position groups spanned by real braces in one system."""
    entries = []
    for order, s in enumerate(braces):
        pos = symbol_positions(L, sy, s.box)
        if len(pos) < 2:
            continue
        group = _best_braced_group(L, sy, s.box, pos)
        if group is None:
            continue
        p = float(real_p(s)) if real_p is not None else float(getattr(s, "p", 0.0))
        entries.append((p, order, group))
    entries.sort(key=lambda e: (-e[0], e[1]))
    taken, out = set(), []
    for _, _, group in entries:
        if any(i in taken for i in group):
            continue
        taken.update(group)
        out.append(list(group))
    return out


def plan_groups_v2(rd):
    """Part groups on the fullest system: lists of staff positions (braced group or singleton)."""
    from ..write import _cls, _real

    L = rd.layout
    if not L.systems:
        return []
    tmpl = max(L.systems, key=lambda sy: len(sy.staves))
    K = len(tmpl.staves)
    braces = [s for s in L.syms if _real(rd, s.i) and _cls(rd, s.i) == "grpSym_brace"]

    def rp(s):
        return rd.tok.get(s.i, {}).get("real", {}).get("p", 0.0)

    spanned = braced_groups(L, tmpl, braces, real_p=rp)
    taken = [False] * K
    groups = []
    for group in spanned:
        if all(0 <= i < K and not taken[i] for i in group):
            for i in group:
                taken[i] = True
            groups.append(group)
    for p in range(K):
        if not taken[p]:
            groups.append([p])
    groups.sort(key=lambda g: g[0])
    return groups


def part_groups_v2(rd, plans):
    """(first part, last part, bracket|brace) for real group symbols spanning parts."""
    from ..write import _cls, _real

    L = rd.layout
    if not L.systems or len(plans) < 2:
        return []
    tmpl = max(L.systems, key=lambda sy: len(sy.staves))
    part_of = {p: n for n, pl in enumerate(plans) for p in pl.staves}
    out = []
    for s in L.syms:
        if not _real(rd, s.i) or _cls(rd, s.i) not in ("grpSym_bracket", "grpSym_brace"):
            continue
        pos = symbol_positions(L, tmpl, s.box)
        parts = sorted({part_of[p] for p in pos if p in part_of})
        if len(parts) >= 2 and (parts[0], parts[-1]) not in [(a, b) for a, b, _ in out]:
            out.append((parts[0], parts[-1],
                        "bracket" if _cls(rd, s.i).endswith("bracket") else "brace"))
    return out


def braced_groups_in_system(L, sy, braces, real_p=None):
    """Disjoint consecutive staff-position groups spanned by braces in ``sy``."""
    return braced_groups(L, sy, braces, real_p=real_p)


def braced_pairs_in_system(L, sy, braces, real_p=None):
    """First positions i of every adjacent staff pair (i, i + 1) a brace spans in ``sy``."""
    return {p for group in braced_groups(L, sy, braces, real_p=real_p) for p in group[:-1]}


# ------------------------------------------------------------------------- brace recovery v2

def _barline_bridges(mask, st0, st1, syms, sp):
    """True when interior or final barlines show vertical ink across the inter-staff gap."""
    gap_top = int(round(float(st0.y1)))
    gap_bot = int(round(float(st1.y0)))
    if gap_bot <= gap_top + 2:
        return True
    H, W = mask.shape
    y0, y1 = max(0, gap_top + 1), min(H, gap_bot - 1)
    if y1 <= y0:
        return False
    lo = max(float(st0.x0), float(st1.x0)) + 2.0 * sp
    hi = min(float(st0.x1), float(st1.x1)) + 1.0 * sp
    if hi <= lo:
        return False
    xs = []
    for s in syms:
        fam = getattr(s, "fam", "")
        box = getattr(s, "box", None)
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        if fam == "barLine" or getattr(s, "cls", "") == "barLine":
            xs.append(0.5 * (float(box[0]) + float(box[2])))
        elif fam == "measure" or getattr(s, "cls", "") == "measure":
            # either edge of a measure box may be a bar line (interior or final)
            xs.extend([float(box[0]), float(box[2])])
    xs = sorted(x for x in xs if lo <= x <= hi)
    if not xs:
        return False
    unique = []
    for x in xs:
        if not unique or x - unique[-1] > sp:
            unique.append(x)
    reach = max(2, int(round(0.35 * sp)))
    hits = checked = 0
    for x in unique:
        xa = max(0, int(round(x)) - reach)
        xb = min(W, int(round(x)) + reach + 1)
        if xb <= xa:
            continue
        checked += 1
        col = np.asarray(mask[y0:y1, xa:xb]).any(axis=1)
        if float(col.mean()) >= 0.75:
            hits += 1
    return checked > 0 and (hits >= 2 or hits / checked >= 0.5)


def _real_group_kind(rd, s):
    r = rd.tok.get(getattr(s, "i", -1))
    if not isinstance(r, dict):
        return None
    if float((r.get("real") or {}).get("p", 0.0)) < 0.5:
        return None
    c = str((r.get("cls") or {}).get("v") or "")
    return c if c in ("grpSym_brace", "grpSym_bracket") else None


def _first_clef(rd, st, inherited: str = "") -> str:
    """The staff's opening clef, inherited across a continuation system with no printed clef."""
    bars = getattr(st, "bars", ()) or ()
    rec = rd.tok.get(bars[0]) if bars else None
    if isinstance(rec, dict) and isinstance(rec.get("clef"), dict):
        c = rec["clef"].get("v")
        if c:
            return str(c)
    return inherited


def recover_missing_braces_v2(rd, image=None) -> int:
    """Synthesize missing grand-staff braces on 2-staff and 3+ staff systems.

    A pair of adjacent keyboard-clef staves (G-above-F) whose interior/final bar-line ink
    crosses the inter-staff gap is one keyboard part even inside a 3+ staff system (e.g. a
    voice staff above a piano).  Clef state is carried into continuation systems whose first
    bar prints no clef.  An existing real brace covering the pair blocks synthesis; a bracket
    does not (a keyboard brace can still be missing inside a bracketed family).
    """
    lay = getattr(rd, "layout", None)
    tok = getattr(rd, "tok", None)
    if lay is None or not isinstance(tok, dict) or image is None:
        return 0
    systems = list(getattr(lay, "systems", ()) or ())
    staves = list(getattr(lay, "staves", ()) or ())
    syms = list(getattr(lay, "syms", ()) or ())
    if not systems or not staves:
        return 0

    def clef_family(c):
        if not c:
            return ""
        if c.startswith("G"):
            return "G"
        if c.startswith("F"):
            return "F"
        return ""

    try:
        gray = np.asarray(image.convert("L") if hasattr(image, "convert") else image)
        from .. import front

        mask = front.ink_mask(gray)
    except Exception:
        return 0
    from .geometry import synthetic_token
    from .staves_grid import _SyntheticSymbol

    added = 0
    last_clefs: dict[int, str] = {}
    for sy in systems:
        local = list(sy.staves)
        system_clefs: dict[int, str] = {}
        for pos, k in enumerate(local):
            if not (0 <= k < len(staves)):
                system_clefs[pos] = ""
                continue
            c = _first_clef(rd, staves[k], last_clefs.get(pos, ""))
            system_clefs[pos] = c
            if c:
                last_clefs[pos] = c
        if len(local) < 2:
            continue
        for j in range(len(local) - 1):
            k0, k1 = local[j], local[j + 1]
            if not (0 <= k0 < len(staves) and 0 <= k1 < len(staves)):
                continue
            st0, st1 = staves[k0], staves[k1]
            sp = max(1.0, 0.5 * (float(st0.sp) + float(st1.sp)))
            if float(st1.y0) - float(st0.y1) > 14.0 * sp:
                continue
            c0, c1 = system_clefs.get(j, ""), system_clefs.get(j + 1, "")
            # a grand staff is a treble-clef upper staff over a bass-clef lower staff;
            # two treble staves (e.g. two violins) are separate parts
            if not (clef_family(c0) == "G" and clef_family(c1) == "F"):
                continue
            y0, y1 = min(float(st0.y0), float(st1.y0)), max(float(st0.y1), float(st1.y1))
            covered = False
            for s in syms:
                if _real_group_kind(rd, s) != "grpSym_brace":
                    continue
                box = s.box
                if box[1] <= y0 + sp and box[3] >= y1 - sp and \
                        box[0] <= min(st0.x0, st1.x0) + 1.0 * sp:
                    covered = True
                    break
            if covered:
                continue
            if not _barline_bridges(mask, st0, st1, syms, sp):
                continue
            next_id = max(
                [int(getattr(s, "i", -1)) for s in syms] +
                [int(k) for k in tok if isinstance(k, int)] + [-1]
            ) + 1
            x1 = max(0.0, min(float(st0.x0), float(st1.x0)))
            x0 = max(0.0, x1 - 2.0 * sp)
            x1 = max(x0 + 2.0, x1 - 0.5 * sp)
            brace = _SyntheticSymbol(
                i=next_id, cls="grpSym_brace", fam="grpSym", staff=k0, bar=0,
                box=(x0, y0, x1, y1), p=0.99,
            )
            lay.syms.append(brace)
            syms.append(brace)
            tok[next_id] = synthetic_token("grpSym_brace")
            added += 1
    return added
