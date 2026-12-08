"""Workstation = monitor / laptop / mouse / keyboard (COCO classes), detected automatically, no hand-drawn zones."""
from collections import deque

import numpy as np
from ultralytics import YOLO


class DeskDetector:
    """Detect every `every` seconds and merge the last 3 detections, since monitors are often hidden by people."""
    CLASSES = [62, 63, 64, 66]  # tv (monitor), laptop, mouse, keyboard

    def __init__(self, model, every, imgsz, device=None, conf=0.5):
        self.model, self.every, self.imgsz, self.device, self.conf = YOLO(model), every, imgsz, device, conf
        self.hist, self.boxes, self.last = deque(maxlen=3), np.zeros((0, 4)), None

    def update(self, t, frame):
        """t = time in seconds (video time or wall clock); detect when >= `every` s passed since the last run."""
        if self.last is None or t - self.last >= self.every:
            self.last = t
            r = self.model.predict(frame, classes=self.CLASSES, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                   verbose=False)[0]
            self.hist.append(r.boxes.xyxy.cpu().numpy())
            self.boxes = np.concatenate(list(self.hist))

    def near(self, box, margin):
        return near_any(box, self.boxes, margin)


def near_any(box, objs, margin):
    """Whether any equipment box touches the person box widened horizontally by margin * width."""
    m = margin * (box[2] - box[0])
    return bool(len(objs)) and bool(((objs[:, 0] < box[2] + m) & (objs[:, 2] > box[0] - m) &
                                     (objs[:, 1] < box[3]) & (objs[:, 3] > box[1])).any())
