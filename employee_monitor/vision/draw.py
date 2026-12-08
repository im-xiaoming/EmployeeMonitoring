"""Annotate a frame: person boxes + state labels, skeletons, workstation equipment."""
import cv2
import numpy as np

from .posture import L_HIP, L_SH, R_HIP, R_SH

COLORS = {"working": (0, 200, 0), "not working": (0, 0, 255), "?": (200, 200, 200)}
EQUIPMENT_COLOR = (255, 160, 0)
# COCO-17 skeleton: face, arms, torso, legs
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]
TORSO = (L_SH, R_SH, L_HIP, R_HIP)


def draw_pose(img, kps, conf, kp_conf):
    """Lines between keypoints above kp_conf; the 4 torso points used for sit/stand are drawn larger, in yellow."""
    ok = conf >= kp_conf
    pts = kps.astype(int)
    for a, b in SKELETON:
        if ok[a] and ok[b]:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), (255, 200, 0), 2)
    for k in np.flatnonzero(ok):
        torso = k in TORSO
        cv2.circle(img, tuple(pts[k]), 4 if torso else 3, (0, 255, 255) if torso else (255, 255, 255), -1)


def draw_frame(frame, people, equipment, kp_conf, show_pose=True):
    """Copy of `frame` with every person (from Monitor.process) and the equipment boxes drawn on it."""
    img = frame.copy()
    for p in people:
        x1, y1, x2, y2 = p["box"]
        color = COLORS[p["state"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        if show_pose and p["kps"] is not None:
            draw_pose(img, p["kps"], p["kps_conf"], kp_conf)
        label = f"#{p['id']} {p['state']}" + (" [desk]" if p["at_desk"] else "")
        cv2.putText(img, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    for b in equipment.astype(int):
        cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), EQUIPMENT_COLOR, 1)
    return img
