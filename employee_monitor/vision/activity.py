"""WorkSight activity model (MViT-v2-S, huggingface.co/MMMJavid/WorkSight-Activity-MViT, CC BY-NC 4.0: non-commercial):
a ~3 s clip of one person crop -> eating | sitting_idle | sleeping | using_phone | walking | working.
Loaded with our own code (torchvision + safetensors), not the repo's inference.py."""
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from torchvision.models.video import mvit_v2_s

MARGIN = 0.18  # same person crop as WorkSight was trained on: box + 18%, squashed to 224x224


class ActivityClassifier:
    """Keeps the last clip_seconds of crops per tracker ID and classifies a person every `every` seconds."""

    def __init__(self, model_dir, every=3.0, threshold=None, working=None):
        """threshold: min probability of a label (default: the model's 0.6); working: labels that count as working."""
        d = Path(model_dir)
        if not (d / "model.safetensors").is_file():
            raise FileNotFoundError(f"WorkSight model not found in {d} (see README)")
        self.cfg = cfg = json.loads((d / "config.json").read_text())
        self.labels = [cfg["id2label"][str(i)] for i in range(cfg["num_classes"])]
        model = mvit_v2_s(weights=None)
        model.head[1] = torch.nn.Linear(model.head[1].in_features, cfg["num_classes"])
        model.load_state_dict(load_file(str(d / "model.safetensors")))
        self.model = model.eval()
        self.every, self.size, self.n = every, cfg["image_size"], cfg["num_frames"]
        self.threshold = cfg["uncertain_threshold"] if threshold is None else threshold
        self.working = set(working or cfg["penalty_policy"]["productive"])
        self.clips = {}     # tid -> deque[(t, crop RGB)]
        self.result = {}    # tid -> (t, label or "uncertain", top probability)
        self.last_ms = 0.0  # time of the last forward pass, for the UI
        # ~1.3 s per pass on CPU (0.75 s alone): run it beside the detector instead of stalling every frame.
        # Tried on an i5-12400F: OpenVINO FP32 = same speed, NNCF INT8 = slower and 16% label agreement,
        # batching and torch thread count = no gain (compute-bound).
        self.pool, self.job = ThreadPoolExecutor(1, thread_name_prefix="activity"), None

    def update(self, t, frame, boxes, ids):
        """Add this frame's crops; when the background pass is free, start one for the person waiting longest.
        shortcut: one pass at a time (~1.3 s on CPU), so with N people each is re-labelled every ~max(every, 1.5N) s;
        upgrade: batch several people per pass or run the model on a GPU / OpenVINO."""
        h, w = frame.shape[:2]
        for box, tid in zip(boxes, ids):
            x1, y1, x2, y2 = box
            dx, dy = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
            crop = frame[max(0, int(y1 - dy)):min(h, int(y2 + dy)), max(0, int(x1 - dx)):min(w, int(x2 + dx))]
            if crop.size:
                clip = self.clips.setdefault(tid, deque())
                clip.append((t, cv2.cvtColor(cv2.resize(crop, (self.size, self.size)), cv2.COLOR_BGR2RGB)))
                while t - clip[0][0] > self.cfg["clip_seconds"]:
                    clip.popleft()
        for tid in [k for k, c in self.clips.items() if t - c[-1][0] > self.cfg["clip_seconds"]]:
            del self.clips[tid]  # person gone
            self.result.pop(tid, None)
        due = [tid for tid in ids if tid in self.clips and len(self.clips[tid]) >= 4
               and t - self.clips[tid][0][0] >= self.cfg["clip_seconds"] * 0.6
               and t - self.result.get(tid, (-1e9,))[0] >= self.every]
        if self.job and self.job[2].done():
            tid, jt, fut = self.job
            self.job = None
            if tid in self.clips:  # result() re-raises a failed pass in the worker, which reports it
                self.result[tid] = (jt, *fut.result())
        if due and self.job is None:
            tid = min(due, key=lambda k: self.result.get(k, (-1e9,))[0])  # longest waiting first
            self.job = (tid, t, self.pool.submit(self.classify, [f for _, f in self.clips[tid]]))

    @torch.no_grad()
    def classify(self, frames):
        """frames: list of RGB 224x224 crops (any count) -> (label or 'uncertain', top probability)."""
        idx = np.linspace(0, len(frames) - 1, self.n).round().astype(int)
        x = torch.from_numpy(np.stack([frames[i] for i in idx])).permute(3, 0, 1, 2)[None].float().div(255)
        x = (x - self.cfg["mean"][0]) / self.cfg["std"][0]
        start = time.perf_counter()
        p = self.model(x).softmax(1)[0].numpy()  # no flip averaging: half the CPU cost
        self.last_ms = (time.perf_counter() - start) * 1000
        k = int(p.argmax())
        return (self.labels[k] if p[k] >= self.threshold else "uncertain"), float(p[k])

    def vote(self, tid):
        """'Not working' vote from the latest label: a working activity -> 0, any other -> 1, unknown -> None."""
        r = self.result.get(tid)
        if r is None or r[1] == "uncertain":  # unknown: the caller falls back to the pose/desk vote
            return None
        return 0.0 if r[1] in self.working else 1.0

    def label(self, tid):
        """(label or 'uncertain', top probability) of the latest pass, or (None, None)."""
        r = self.result.get(tid)
        return (None, None) if r is None else (r[1], r[2])
