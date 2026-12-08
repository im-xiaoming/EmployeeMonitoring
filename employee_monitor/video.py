"""Whole video file -> annotated video + per-frame CSV of raw signals (for tools/tune.py)."""
import csv
from pathlib import Path

import cv2

from .config import Config
from .vision import draw_frame
from .vision import Monitor

CSV_HEADER = ["frame", "t", "id", "x1", "y1", "x2", "y2", "ratio", "hip", "cut", "at_desk", "speed",
              "vote_ema", "state"]


def fmt(v):
    return "" if v is None else f"{v:.2f}"


def run(source, out_video="outputs/pipeline/out.mp4", out_csv="outputs/pipeline/metrics.csv", cfg=None):
    """Process video file `source`. Returns {track_id: {'working': s, 'not working': s, '?': s}}."""
    cfg = cfg or Config()
    mon = Monitor(cfg)
    for p in (out_video, out_csv):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    step = max(1, round(fps / cfg.process_fps)) if cfg.process_fps else 1
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (w, h))
    with open(out_csv, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(CSV_HEADER)
        i = -1
        while True:
            i += 1
            if i % step:  # skipped frame: grab without decoding
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            t = i / fps
            people = mon.process(frame, t)
            for p in people:
                log.writerow([i, f"{t:.2f}", p["id"], *p["box"], fmt(p["ratio"]), fmt(p["hip"]), int(p["cut"]),
                              int(p["at_desk"]), fmt(p["speed"]), fmt(p["vote"]), p["state"]])
            writer.write(draw_frame(frame, people, mon.equipment, cfg.kp_conf, cfg.draw_pose))
    cap.release()
    writer.release()
    return {tid: dict(tr.secs) for tid, tr in mon.tracks.items()}
