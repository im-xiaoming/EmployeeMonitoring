"""Finding and tracking people, and how often frames are analysed."""
from dataclasses import dataclass


@dataclass
class Detection:
    # Defaults = CPU-only real time: YOLO11n OpenVINO INT8 (Intel CPU). Make the INT8 detector once with
    #   venv\Scripts\python tools\export_openvino.py videos\<your camera videos>.mp4
    # Without OpenVINO:  --detector yolo11n.pt
    # Max accuracy on a GPU:  --device 0 --detector yolo11s.pt --imgsz 1280 --process-fps 0 --pose-every 0 --desk-every 1

    # A plain detector finds and tracks people (it still fires when only a head and shoulders show above a desk
    # partition).
    detector: str = "yolo11n_int8_openvino_model"
    overlap: float = 0.8                   # one person detected twice (head box inside a full-body box): when this share
                                           # of the smaller box lies inside another, drop the lower-confidence one (0 = off)
    imgsz: int = 960                       # detector input; 1280 catches smaller, more distant people but is ~2x slower
    tracker: str = ""                      # "" = tracker.yaml (BoT-SORT + Re-ID) for .pt models,
                                           # tracker_noreid.yaml for OpenVINO models (they give no Re-ID features)

    # Speed. States change over seconds, so 5 analysed frames per second is enough (16 fps measured: no more accurate,
    # ~2x slower, more ID switches).
    device: str = "cpu"                    # "cpu", or "0" for the first GPU ("" = GPU if available)
    process_fps: float = 5                 # frames per second to analyse (0 = every frame); others are skipped undecoded
