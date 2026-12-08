"""Monitor: one camera, frame by frame. YOLO detector + tracker -> RTMPose keypoints per person -> posture,
workstation proximity -> per-person state. Used by the video-file runner and by the live service."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from ..config import Config
from .desk import DeskDetector
from .posture import hip_angle, measure, rtm_keypoints, stand_vote
from .state import Track, not_working_vote


def check_models(cfg):
    if cfg.posture and not Path(cfg.pose_model).is_file():
        raise FileNotFoundError(f"Khong thay mo hinh RTMPose: {cfg.pose_model} (xem README)")
    if cfg.detector.endswith("_openvino_model") and not Path(cfg.detector).is_dir():
        raise FileNotFoundError(f"Chua co mo hinh {cfg.detector}. Chay: venv\\Scripts\\python tools\\export_openvino.py "
                                "<video camera>.mp4  (hoac dung --detector yolo11n.pt)")


class Monitor:
    """One camera: its own models, tracker state and per-person Tracks. Not thread-safe; one thread per Monitor."""

    def __init__(self, cfg=None):
        self.cfg = cfg = cfg or Config()
        check_models(cfg)
        # Exported models cannot give Re-ID features (Ultralytics would download and run a separate classifier)
        reid = "openvino" not in cfg.detector
        self.tracker = cfg.tracker or str(Path(__file__).with_name("tracker.yaml" if reid else "tracker_noreid.yaml"))
        self.dev = cfg.device or None
        self.model = YOLO(cfg.detector)
        self.pose = None
        if cfg.posture:
            from rtmlib import RTMPose  # lazy: not needed for top-down cameras
            self.pose = RTMPose(cfg.pose_model, model_input_size=(192, 256), backend="openvino", device="cpu")
        self.desk = DeskDetector(cfg.desk_model, cfg.desk_every, cfg.imgsz, self.dev, cfg.desk_conf) if cfg.desk else None
        self.tracks = defaultdict(Track)
        self.last_t = None

    @property
    def equipment(self):
        """Workstation equipment boxes (N, 4) currently known."""
        return self.desk.boxes if self.desk else np.zeros((0, 4))

    def process(self, frame, t):
        """Analyse one frame taken at time t (seconds). Returns one dict per tracked person."""
        cfg, tracks, h = self.cfg, self.tracks, frame.shape[0]
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        r = self.model.track(frame, persist=True, tracker=self.tracker, classes=[0], imgsz=cfg.imgsz, device=self.dev,
                             verbose=False)[0]
        if self.desk:
            self.desk.update(t, frame)
        if r.boxes.id is None:
            return []
        boxes, ids = r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().tolist()
        if self.pose:
            self._update_pose(frame, t, boxes, ids, h)
        people = []
        for box, tid in zip(boxes, ids):
            tr = tracks[tid]
            at_desk = bool(self.desk and self.desk.near(box, cfg.desk_margin))
            speed = tr.speed(t, box)
            vote = not_working_vote(stand_vote(tr.ratio, tr.cut, cfg, tr.hip), at_desk, speed, cfg)
            state = tr.update(t, vote, dt, cfg)
            # pose runs every pose_every s; between runs the keypoints follow the box
            kps = None if tr.kps_rel is None else box[:2] + tr.kps_rel * (box[2:] - box[:2])
            people.append(dict(id=tid, box=[int(v) for v in box], state=state, at_desk=at_desk, ratio=tr.ratio,
                               hip=tr.hip, cut=tr.cut, speed=speed, vote=tr.vote, kps=kps, kps_conf=tr.kps_conf))
        return people

    def _update_pose(self, frame, t, boxes, ids, frame_h):
        """RTMPose only for people whose posture is older than pose_every."""
        cfg = self.cfg
        due = [k for k, tid in enumerate(ids)
               if self.tracks[tid].pose_t is None or t - self.tracks[tid].pose_t >= cfg.pose_every]
        for k, (kps, conf) in zip(due, rtm_keypoints(self.pose, frame, boxes[due])):
            tr = self.tracks[ids[k]]
            tr.ratio, tr.cut = measure(boxes[k], kps, conf, frame_h, cfg.kp_conf)
            tr.hip = hip_angle(kps, conf, cfg.kp_conf)
            tr.pose_t = t
            tr.set_kps(boxes[k], kps, conf)
