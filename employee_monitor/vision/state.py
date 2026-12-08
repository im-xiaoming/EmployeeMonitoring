"""Fuse signals into a 'not working' vote and keep each person's state over time."""
from collections import defaultdict, deque

import numpy as np


def not_working_vote(pose, at_desk, speed, cfg):
    """'Not working' vote: 1 = standing / moving, 0 = seated, None = unknown.
    Standing STILL next to workstation equipment still counts as working. It must be still because in the 2D image,
    people walking along the aisle in front of a row of desks also 'touch' the monitors (on worktime.mp4, without
    this condition agreement dropped from 83% to 73%)."""
    if not cfg.posture:  # top-down camera: staying in place = working, moving around = not working
        return None if speed is None else float(speed >= cfg.desk_max_speed)
    if pose is None:
        return None
    still = speed is not None and speed < cfg.desk_max_speed
    return 0.0 if cfg.desk and at_desk and still else float(pose)


class Track:
    """State of one person (one tracker ID): '?' | 'working' | 'not working', plus total seconds in each state."""

    def __init__(self):
        self.vote = None               # EMA of the 'not working' vote (0..1)
        self.state, self.pending, self.pending_since = "?", None, None
        self.secs = defaultdict(float)
        self.centers = deque()         # (t, cx, cy, box height) over the last ~1 s
        self.ratio, self.cut, self.pose_t = None, False, None  # last posture measurement and its time
        self.hip = None                # last hip angle (deg), None if knees/hips not visible
        self.kps_rel, self.kps_conf = None, None  # last keypoints, relative to the box (0..1), for drawing

    def set_kps(self, box, kps, conf):
        """Keep keypoints relative to the box so they can be redrawn on later boxes between pose updates."""
        if kps is None:
            self.kps_rel = self.kps_conf = None
        else:
            self.kps_rel, self.kps_conf = (kps - box[:2]) / np.maximum(box[2:] - box[:2], 1), conf

    def speed(self, t, box):
        """Speed of the box centre over the last ~1 s, in box heights per second. None until 0.5 s of history."""
        self.centers.append((t, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[3] - box[1]))
        while t - self.centers[0][0] > 1.0:
            self.centers.popleft()
        t0, x0, y0, _ = self.centers[0]
        if t - t0 < 0.5:
            return None
        return float(np.hypot(self.centers[-1][1] - x0, self.centers[-1][2] - y0) / self.centers[-1][3] / (t - t0))

    def update(self, t, vote, dt, cfg):
        """Return the state with hysteresis: switch only after the new state persists for >= hold_sec."""
        if vote is not None:
            a = 1 - 0.8 ** (dt * 25)  # 0.2 per frame at 25 fps; time-based so skipping frames keeps the same smoothing
            self.vote = vote if self.vote is None else (1 - a) * self.vote + a * vote
        if self.vote is not None:
            raw = "not working" if self.vote > 0.5 else "working"
            if self.state == "?":
                self.state = raw
            elif raw == self.state:
                self.pending = None
            elif raw != self.pending:
                self.pending, self.pending_since = raw, t
            elif t - self.pending_since >= cfg.hold_sec:
                self.state, self.pending = raw, None
        self.secs[self.state] += dt
        return self.state
