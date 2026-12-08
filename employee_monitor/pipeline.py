"""Full pipeline for one video: YOLO detector + tracker -> RTMPose keypoints per person -> posture,
workstation proximity -> state."""
import csv
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

from .config import Config
from .desk import DeskDetector
from .posture import draw_pose, hip_angle, measure, rtm_keypoints, stand_vote
from .state import Track, not_working_vote

COLORS = {"working": (0, 200, 0), "not working": (0, 0, 255), "?": (200, 200, 200)}
CSV_HEADER = ["frame", "t", "id", "x1", "y1", "x2", "y2", "ratio", "hip", "cut", "at_desk", "speed",
              "vote_ema", "state"]


def check_models(cfg):
    if cfg.posture and not Path(cfg.pose_model).is_file():
        raise FileNotFoundError(f"Khong thay mo hinh RTMPose: {cfg.pose_model} (xem README)")
    if cfg.detector.endswith("_openvino_model") and not Path(cfg.detector).is_dir():
        raise FileNotFoundError(f"Chua co mo hinh {cfg.detector}. Chay: venv\\Scripts\\python tools\\export_openvino.py "
                                "<video camera>.mp4  (hoac dung --detector yolo11n.pt)")


def run(source, out_video="outputs/pipeline/out.mp4", out_csv="outputs/pipeline/metrics.csv", cfg=None):
    """Process video `source`, write an annotated video and a per-frame CSV of raw signals.
    Returns {track_id: {'working': seconds, 'not working': seconds, '?': seconds}}."""
    cfg = cfg or Config()
    check_models(cfg)
    for p in (out_video, out_csv):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    # Exported models cannot give Re-ID features (Ultralytics would download and run a separate classifier instead)
    reid = "openvino" not in cfg.detector
    tracker = cfg.tracker or str(Path(__file__).with_name("tracker.yaml" if reid else "tracker_noreid.yaml"))
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    step = max(1, round(fps / cfg.process_fps)) if cfg.process_fps else 1
    dev = cfg.device or None
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (w, h))
    tracks = defaultdict(Track)
    model = YOLO(cfg.detector)
    pose = None
    if cfg.posture:
        from rtmlib import RTMPose  # lazy: not needed for top-down cameras
        pose = RTMPose(cfg.pose_model, model_input_size=(192, 256), backend="openvino", device="cpu")
    desk = DeskDetector(cfg.desk_model, round(fps * cfg.desk_every), cfg.imgsz, dev) if cfg.desk else None

    with open(out_csv, "w", newline="") as f:
        log = csv.writer(f)  # raw signals so tools/tune.py can replay other parameters without re-running models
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
            r = model.track(frame, persist=True, tracker=tracker, classes=[0], imgsz=cfg.imgsz, device=dev,
                            verbose=False)[0]
            t = i / fps
            img = frame.copy()
            if desk:
                desk.update(i, frame)
            if r.boxes.id is not None:
                boxes, ids = r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().tolist()
                if pose:  # keypoints only for people whose posture is older than pose_every
                    due = [k for k, tid in enumerate(ids)
                           if tracks[tid].pose_t is None or t - tracks[tid].pose_t >= cfg.pose_every]
                    for k, (kps, conf) in zip(due, rtm_keypoints(pose, frame, boxes[due])):
                        tr = tracks[ids[k]]
                        tr.ratio, tr.cut = measure(boxes[k], kps, conf, h, cfg.kp_conf)
                        tr.hip = hip_angle(kps, conf, cfg.kp_conf)
                        tr.pose_t = t
                        tr.set_kps(boxes[k], kps, conf)
                for box, tid in zip(boxes, ids):
                    tr = tracks[tid]
                    at_desk = bool(desk and desk.near(box, cfg.desk_margin))
                    speed = tr.speed(t, box)
                    vote = not_working_vote(stand_vote(tr.ratio, tr.cut, cfg, tr.hip), at_desk, speed, cfg)
                    state = tr.update(t, vote, step / fps, cfg)
                    x1, y1, x2, y2 = box.astype(int)
                    fmt = lambda v: "" if v is None else f"{v:.2f}"
                    log.writerow([i, f"{t:.2f}", tid, x1, y1, x2, y2, fmt(tr.ratio), fmt(tr.hip), int(tr.cut),
                                  int(at_desk), fmt(speed), fmt(tr.vote), state])
                    cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[state], 2)
                    if cfg.draw_pose and tr.kps_rel is not None:  # pose runs every pose_every s: follow the box
                        draw_pose(img, box[:2] + tr.kps_rel * (box[2:] - box[:2]), tr.kps_conf, cfg.kp_conf)
                    label = f"#{tid} {state}" + (" [desk]" if at_desk else "")
                    cv2.putText(img, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[state], 2)
            if desk:
                for b in desk.boxes.astype(int):
                    cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (255, 160, 0), 1)
            writer.write(img)
    cap.release()
    writer.release()
    return {tid: dict(tr.secs) for tid, tr in tracks.items()}
