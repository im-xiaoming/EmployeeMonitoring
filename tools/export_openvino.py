"""Export the person detector to OpenVINO INT8 for CPU-only real time (Intel CPUs).
INT8 calibration uses frames from your own videos (no dataset download); ~300 frames from the real cameras is best.
Run:  venv\\Scripts\\python tools\\export_openvino.py videos\\worktime.mp4 videos\\cctv2.mp4 videos\\cctv3.mp4
      [--detector yolo11n.pt]
Makes <name>_int8_openvino_model\\ in the current folder (the project root)."""
import argparse
import tempfile
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

PER_VIDEO = 100  # calibration frames per video


def main():
    p = argparse.ArgumentParser()
    p.add_argument("videos", nargs="+", help="videos used for INT8 calibration")
    p.add_argument("--detector", default="yolo11n.pt")
    a = p.parse_args()
    root = Path(tempfile.mkdtemp())
    (root / "images").mkdir()
    k = 0
    for v in a.videos:
        cap = cv2.VideoCapture(v)
        if not cap.isOpened():
            p.error(f"Khong mo duoc video: {v}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for j in range(0, n, max(1, n // PER_VIDEO)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, j)
            ok, f = cap.read()
            if ok:
                cv2.imwrite(str(root / "images" / f"{k}.jpg"), f)
                k += 1
    print(f"{k} khung hinh hieu chinh")
    # Calibration only needs images; labels are absent on purpose (Ultralytics warns, that is fine).
    data = root / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(root), "train": "images", "val": "images", "names": {0: "person"}}))
    YOLO(a.detector).export(format="openvino", imgsz=960, dynamic=True, int8=True, data=str(data), fraction=1.0)


if __name__ == "__main__":
    main()
