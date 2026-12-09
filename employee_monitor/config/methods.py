"""The analysis methods the dashboard offers, and which settings belong to each."""

# Settings that matter for each method (the settings page shows "common" + the chosen method's)
METHOD_FIELDS = {
    "common": ["imgsz", "overlap", "process_fps", "hold_sec"],
    "baseline": ["kp_conf", "pose_every", "hip_angle", "stand_ratio", "draw_pose", "desk", "desk_every", "desk_conf",
                 "desk_margin", "desk_max_speed"],
    "topdown": ["desk_max_speed"],
    "worksight": ["activity_every", "activity_threshold", "activity_working"],
}

# Analysis presets the dashboard offers per source: name -> (UI label, Config overrides)
PRESETS = {
    "baseline": ("Baseline: posture + workstation", {"posture": True, "activity": False}),
    "topdown": ("Top-down camera: movement only", {"posture": False, "activity": False}),
    "worksight": ("WorkSight MViT only (activity)", {"activity": True}),
}
