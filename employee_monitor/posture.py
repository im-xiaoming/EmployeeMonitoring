"""Sitting vs standing from RTMPose body keypoints (17 COCO points). Face points are not used; works from behind."""
import cv2
import numpy as np

L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE = 5, 6, 11, 12, 13, 14
KP_CONF = 0.3  # RTMPose SimCC scores; real calls pass cfg.kp_conf


def measure(box, kps, conf, frame_h, kp_conf=KP_CONF):
    """(ratio, cut): ratio = box height / torso length (shoulders -> hips); cut = box clipped by the bottom frame edge.
    Knees are not used: with a high camera looking down, a seated person's knees appear BELOW the hips
    (measured on worktime.mp4)."""
    if min(conf[[L_SH, R_SH, L_HIP, R_HIP]]) < kp_conf:
        return None, False
    torso = np.linalg.norm((kps[L_HIP] + kps[R_HIP]) / 2 - (kps[L_SH] + kps[R_SH]) / 2)
    if torso < 5:
        return None, False
    return float((box[3] - box[1]) / torso), bool(box[3] >= frame_h - 3)


def hip_angle(kps, conf, kp_conf=KP_CONF):
    """Angle shoulders-hips-knees in degrees (midpoints of left/right), None if any of the 6 points is unsure.
    Standing ~176 deg, sitting ~108 deg (medians on worktime.mp4). Knees are hidden by desks for many seated people,
    so this is often None; then the box ratio is used."""
    if min(conf[[L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE]]) < kp_conf:
        return None
    sh, hip, knee = ((kps[a] + kps[b]) / 2 for a, b in ((L_SH, R_SH), (L_HIP, R_HIP), (L_KNEE, R_KNEE)))
    v1, v2 = sh - hip, knee - hip
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    return None if n < 1 else float(np.degrees(np.arccos(np.clip(v1 @ v2 / n, -1, 1))))


def stand_vote(ratio, cut, cfg, hip=None):
    """1 = standing, 0 = sitting, None = unknown. The hip angle wins when measured (worktime, same samples:
    93% vs 78% for the box ratio, stable for thresholds 150-165 deg); otherwise the box ratio."""
    if hip is not None and cfg.hip_angle:
        return int(hip > cfg.hip_angle)
    if ratio is None:
        return None
    if cut:  # clipped at the bottom edge: measured ratio <= true ratio, so only "standing" can be concluded
        return 1 if ratio > cfg.stand_ratio else None
    return int(ratio > cfg.stand_ratio)


def rtm_keypoints(rtm, frame, boxes):
    """RTMPose (rtmlib) on each person box -> [(kps (17, 2) in frame coords, conf (17,))]. RTMPose always returns
    17 points per box (no 'no person' case); low SimCC scores mark points it could not see."""
    if not len(boxes):
        return []  # rtmlib treats an empty box list as "use the whole image"
    kps, conf = rtm(frame, bboxes=boxes.tolist())
    return list(zip(kps, conf))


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
