"""Tune employee_monitor parameters by replaying the logic on a metrics CSV (YOLO is not re-run).

Ground truth: Aivilon labels burned into worktime.mp4 (red box = stop_working, green = working).
Run:  venv\\Scripts\\python tools\\tune.py videos\\worktime.mp4 outputs\\pipeline\\metrics_worktime.csv
Warning: only one ~54 s labelled video -> easy to overfit; prefer stable parameters over the single best score.
"""
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from employee_monitor.config import Config  # noqa: E402
from employee_monitor.vision.posture import stand_vote  # noqa: E402
from employee_monitor.vision.state import Track, not_working_vote  # noqa: E402


def vendor_labels(video, rows):
    """(frame, id) -> True if Aivilon labels stop_working, False if working; people without a label are skipped."""
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[int(r["frame"])].append(r)
    out, cap, i = {}, cv2.VideoCapture(video), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        for r in by_frame.get(i, []):
            x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
            roi = f[max(0, y1 - 25):y2 + 10, max(0, x1 - 10):x2 + 10].astype(int)
            b, g, rr = roi[..., 0], roi[..., 1], roi[..., 2]
            red, green = ((rr > 180) & (g < 80) & (b < 80)).sum(), ((g > 150) & (rr < 100) & (b < 100)).sum()
            if max(red, green) > 40:
                out[(i, r["id"])] = red > green
        i += 1
    return out


def replay(rows, labels, fps, **params):
    a = Config(**params)
    tracks = defaultdict(Track)
    hit = known = total = 0
    frames = sorted({int(r["frame"]) for r in rows})
    dt = min((b - a for a, b in zip(frames, frames[1:])), default=1) / fps  # rows may skip frames (process_fps)
    for r in rows:
        ratio = float(r["ratio"]) if r["ratio"] else None
        hip = float(r["hip"]) if r.get("hip") else None  # older CSVs have no hip column
        speed = float(r["speed"]) if r["speed"] else None
        vote = not_working_vote(stand_vote(ratio, r["cut"] == "1", a, hip), r["at_desk"] == "1", speed, a)
        state = tracks[r["id"]].update(float(r["t"]), vote, dt, a)
        lab = labels.get((int(r["frame"]), r["id"]))
        if lab is not None:
            total += 1
            if state != "?":
                known += 1
                hit += (state == "not working") == lab
    return hit / max(known, 1), known / max(total, 1)


def main():
    video, metrics = sys.argv[1:3]
    rows = list(csv.DictReader(open(metrics)))
    fps = cv2.VideoCapture(video).get(cv2.CAP_PROP_FPS) or 25
    labels = vendor_labels(video, rows)
    print(f"{len(labels)} mau co nhan Aivilon\n")
    grid = dict(hip_angle=[0, 150, 160, 170], stand_ratio=[1.6, 1.8, 2.0, 2.2, 2.5], hold_sec=[0.5, 1.0, 2.0, 3.0],
                desk=[False, True], desk_max_speed=[0.1, 0.2, 0.4])
    res = []
    for combo in itertools.product(*grid.values()):
        p = dict(zip(grid, combo))
        if not p["desk"] and p["desk_max_speed"] != 0.2:
            continue
        acc, cov = replay(rows, labels, fps, **p)
        res.append((acc, cov, p))
    base = next(r for r in res if r[2] == dict(hip_angle=0, stand_ratio=2.5, hold_sec=1.0, desk=False,
                                               desk_max_speed=0.2))
    print(f"moc (chi pose, nhu truoc): khop {base[0]:.3f}, da xac dinh {base[1]:.2f}")
    r = next(r for r in res if r[2] == {**base[2], "desk": True})  # effect of the desk rule alone
    print(f"  desk=True: khop {r[0]:.3f}, da xac dinh {r[1]:.2f}")
    print("\nTop 8:")
    for acc, cov, p in sorted(res, key=lambda r: -r[0] * r[1])[:8]:
        print(f"  khop {acc:.3f} | xac dinh {cov:.2f} | {p}")


if __name__ == "__main__":
    main()
