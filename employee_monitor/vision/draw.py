"""Annotate a frame: person boxes + state labels, skeletons, workstation equipment."""
import cv2
import numpy as np

from .posture import L_HIP, L_SH, R_HIP, R_SH

COLORS = {"working": (128, 222, 74), "not working": (80, 80, 240), "?": (210, 210, 210)}  # BGR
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


def draw_tag(img, text, x, y, color, scale):
    """Filled tag with dark text, its bottom-left at (x, y); kept inside the frame."""
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    pad = max(2, int(th * 0.35))
    x = min(max(0, x), max(0, img.shape[1] - tw - 2 * pad))
    y = max(th + 2 * pad, y)
    cv2.rectangle(img, (x, y - th - 2 * pad), (x + tw + 2 * pad, y), color, -1)
    cv2.putText(img, text, (x + pad, y - pad), font, scale, (20, 20, 20), thick, cv2.LINE_AA)


def draw_frame(frame, people, equipment, kp_conf, show_pose=True):
    """Copy of `frame` with every person (from Monitor.process) and the equipment boxes drawn on it:
    translucent box + thin border + 'ID n - STATE' tag; people with no state yet get a plain grey 'PERSON' tag."""
    img = frame.copy()
    h, w = img.shape[:2]
    scale = max(0.35, h / 1800)  # tag size follows the video resolution
    for b in equipment.astype(int):
        cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), EQUIPMENT_COLOR, 1)
    for p in people:
        x1, y1, x2, y2 = (int(v) for v in np.clip(p["box"], 0, [w - 1, h - 1, w - 1, h - 1]))
        color = COLORS[p["state"]]
        if p["state"] != "?" and x2 > x1 and y2 > y1:
            roi = img[y1:y2, x1:x2]
            cv2.addWeighted(np.full_like(roi, color), 0.22, roi, 0.78, 0, dst=roi)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        if show_pose and p["kps"] is not None:
            draw_pose(img, p["kps"], p["kps_conf"], kp_conf)
        if p["state"] == "?":
            text = "PERSON"
        else:
            text = f"ID {p['id']} - {p['state'].upper()}"
            act, conf = p.get("activity"), p.get("conf")
            pct = "" if conf is None else f" {conf:.0%}"
            if act and act != "working":  # WorkSight: the percent belongs to the activity it saw
                text += f" ({act.replace('_', ' ').upper()}{pct})"
            else:
                text += pct
        draw_tag(img, text, x1, y1, color, scale)
    return img
