"""copisteria: optical music recognition reader.

``FORK_FEATURES`` advertises the general OMR fixes wired into this fork.
"""

FORK_FEATURES: frozenset[str] = frozenset({
    "non_overlapping_staves",
    "ink_staves_coverage_guard",
    "restore_dropped_staves",
    "grand_staff_brace_recovery",
    "mid_bar_clef_state",
    "cross_voice_spanners",
    "assign_inside_staff",
    "assign_ottava_staff",
    "inside_staff_positions",
    "fast_runs",
    "tremolos",
    "triplets",
})
