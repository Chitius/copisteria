"""copisteria: optical music recognition reader.

``FORK_FEATURES`` advertises the default-on general OMR fixes verified on the
351-page OMR-NED ablation and wired into this fork.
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
