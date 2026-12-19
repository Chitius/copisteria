"""General, PDF-vector-independent OMR hook fixes ported into ``copisteria``.

These are the portable hooks from ``scorepipe/omr_hooks`` (assignment guards, dropped-staff
restoration / grand-staff brace recovery, fast-run normalization, two-note tremolos and
beamed triplets).  Nothing here reads a PDF vector sidecar: the octave reconciliation hook
stays in ``scorepipe``.

Feature groups can be toggled for A/B benchmarking with :data:`FIX_FLAGS`, opted in per name
with ``COPISTERIA_ENABLE_FORK_FIXES=fast_runs,triplets``, or disabled all at once with
``COPISTERIA_DISABLE_FORK_FIXES=1``.
"""

from __future__ import annotations

import os

from .assign import (
    fix_inside_staff_assignments,
    fix_inside_staff_positions,
    fix_ottava_staff_assignments,
    ottava_side,
)
from .fast_runs import (
    BEAMED_NOTE_CLASSES,
    NOTE_QUARTER_BEATS,
    RUN_DURATION_BY_BARS,
    normalize_fast_beamed_runs,
    pick_run_duration,
    split_untyped_rests_xml,
)
from .geometry import (
    active_bar_beats,
    active_clef,
    clef_step_offset,
    count_beam_bars,
    has_adjacent_dot,
    has_stem_to_beam,
    is_hollow_notehead,
    measure_number_for,
    parse_meter_beats,
    staff_band,
    synthetic_token,
)
from .staves_grid import (
    EDGE_GAPS,
    EXTENT_SPACES,
    GAP_RATIO,
    MIN_KEPT,
    SPACE_RATIO,
    StaffLine,
    plan_grid_staves,
    recover_missing_grand_staff_braces,
    restore_dropped_staves,
)
from .tremolos import (
    TremoloSpec,
    apply_tremolo_xml,
    normalize_two_note_tremolos,
    split_duration_to_rests,
)
from .triplets import (
    IncompleteTripletSpec,
    apply_incomplete_triplet_xml,
    normalize_beamed_triplets,
)

#: Feature groups wired into ``front`` / ``revise`` / ``write``; set a key to ``False`` to
#: disable just that group for an A/B benchmark run.
#: ``inside_staff_positions``, ``fast_runs`` and ``triplets`` default to ``False`` (opt-in)
#: after 351-page OMR-NED ablation showed regressions from those three ported heuristics.
FIX_FLAGS: dict[str, bool] = {
    "assign_inside_staff": True,
    "assign_ottava_staff": True,
    "inside_staff_positions": False,
    "restore_dropped_staves": True,
    "grand_staff_brace_recovery": True,
    "fast_runs": False,
    "tremolos": True,
    "triplets": False,
    "octave_pedal_guard": True,
    "expression_dash_octave_guard": True,
    "dedupe_spanners": True,
    "classical_pedal_pairing": True,
    "outlier_pitch_guard": True,
    "shared_noteheads": True,
    "measure_neighbor_peaks": True,
    "part_plan_v2": True,
    "barline_revision_v2": True,
    "joint_rhythm_dp": True,
}

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _env_feature_set(name: str) -> frozenset[str]:
    """Parse a comma/semicolon-separated list of feature names from environment variable ``name``."""
    raw = os.environ.get(name, "")
    if not raw.strip():
        return frozenset()
    parts = (item.strip().lower() for item in raw.replace(";", ",").split(","))
    return frozenset(p for p in parts if p)


def fixes_disabled() -> bool:
    """True when ``COPISTERIA_DISABLE_FORK_FIXES`` requests the unmodified upstream path."""
    return os.environ.get("COPISTERIA_DISABLE_FORK_FIXES", "").strip().lower() in _TRUE_VALUES


def enabled(feature: str) -> bool:
    """Whether ``feature`` is enabled (respecting global disable and explicit opt-in env)."""
    if fixes_disabled():
        return False
    if feature in FIX_FLAGS and feature.lower() in _env_feature_set("COPISTERIA_ENABLE_FORK_FIXES"):
        return True
    return bool(FIX_FLAGS.get(feature, False))


__all__ = [
    "BEAMED_NOTE_CLASSES",
    "EDGE_GAPS",
    "EXTENT_SPACES",
    "FIX_FLAGS",
    "GAP_RATIO",
    "IncompleteTripletSpec",
    "MIN_KEPT",
    "NOTE_QUARTER_BEATS",
    "RUN_DURATION_BY_BARS",
    "SPACE_RATIO",
    "StaffLine",
    "TremoloSpec",
    "active_bar_beats",
    "active_clef",
    "apply_incomplete_triplet_xml",
    "apply_tremolo_xml",
    "clef_step_offset",
    "count_beam_bars",
    "enabled",
    "fix_inside_staff_assignments",
    "fix_inside_staff_positions",
    "fix_ottava_staff_assignments",
    "fixes_disabled",
    "has_adjacent_dot",
    "has_stem_to_beam",
    "is_hollow_notehead",
    "measure_number_for",
    "normalize_beamed_triplets",
    "normalize_fast_beamed_runs",
    "normalize_two_note_tremolos",
    "ottava_side",
    "parse_meter_beats",
    "pick_run_duration",
    "plan_grid_staves",
    "recover_missing_grand_staff_braces",
    "restore_dropped_staves",
    "split_duration_to_rests",
    "split_untyped_rests_xml",
    "staff_band",
    "synthetic_token",
]
