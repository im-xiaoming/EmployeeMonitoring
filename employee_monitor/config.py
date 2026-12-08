"""Pipeline parameters. Thresholds were tuned on videos/worktime.mp4 with tools/tune.py."""
from dataclasses import dataclass


@dataclass
class Config:
    # Defaults = CPU-only real time: YOLO11n OpenVINO INT8 (Intel CPU) + RTMPose-m. Make the INT8 detector once with
    #   venv\Scripts\python tools\export_openvino.py videos\<your camera videos>.mp4
    # Without OpenVINO:  --detector yolo11n.pt
    # Max accuracy on a GPU:  --device 0 --detector yolo11s.pt --imgsz 1280 --process-fps 0 --pose-every 0 --desk-every 1

    # A plain detector finds and tracks people (it still fires when only a head and shoulders show above a desk
    # partition); RTMPose then runs on each person box for keypoints.
    detector: str = "yolo11n_int8_openvino_model"
    pose_model: str = "models/rtmpose/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.onnx"
    kp_conf: float = 0.4                   # min confidence of shoulder/hip keypoints (RTMPose SimCC scores run lower;
                                           # 0.2 covers more people but guesses hidden hips more often)
    imgsz: int = 960                       # detector input; 1280 catches smaller, more distant people but is ~2x slower
    tracker: str = ""                      # "" = tracker.yaml (BoT-SORT + Re-ID) for .pt models,
                                           # tracker_noreid.yaml for OpenVINO models (they give no Re-ID features)

    # Speed. States change over seconds, so 5 analysed frames per second is enough (16 fps measured: no more accurate,
    # ~2x slower, more ID switches).
    device: str = "cpu"                    # "cpu", or "0" for the first GPU ("" = GPU if available)
    process_fps: float = 5                 # frames per second to analyse (0 = every frame); others are skipped undecoded
    pose_every: float = 1                  # seconds between keypoint updates per person (0 = every analysed frame)

    # Sitting / standing posture
    posture: bool = True                   # False for top-down cameras: box ratio means nothing there, so the vote is
                                           # only "staying in place" (working) vs "moving" (not working)
    hip_angle: float = 160                 # shoulder-hip-knee angle above this => standing; used when knees are
                                           # visible, else the box ratio below (0 = ratio only)
    stand_ratio: float = 1.8               # box height / torso length above this => standing (tuned for RTMPose-m)
    draw_pose: bool = True                 # draw skeleton + keypoints on the output video
    hold_sec: float = 2.0                  # how long a new state must persist before switching

    # Workstation (monitor / laptop / keyboard / mouse)
    desk: bool = True                      # standing STILL next to workstation equipment still counts as working
    desk_model: str = "yolo11s.pt"
    desk_every: float = 60                 # seconds between equipment detections (equipment barely moves)
    desk_conf: float = 0.5                 # min confidence of an equipment box; 0.25 let ceiling lights / vents pass
    desk_margin: float = 0.3               # widen the person box horizontally by this fraction when matching equipment
    desk_max_speed: float = 0.2            # box heights per second; faster = walking (also used when posture=False)
