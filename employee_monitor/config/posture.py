"""Sitting / standing from RTMPose keypoints (baseline method)."""
from dataclasses import dataclass


@dataclass
class Posture:
    # RTMPose runs on each person box for keypoints.
    pose_model: str = "models/rtmpose/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.onnx"
    kp_conf: float = 0.4                   # min confidence of shoulder/hip keypoints (RTMPose SimCC scores run lower;
                                           # 0.2 covers more people but guesses hidden hips more often)
    pose_every: float = 1                  # seconds between keypoint updates per person (0 = every analysed frame)
    posture: bool = True                   # False for top-down cameras: box ratio means nothing there, so the vote is
                                           # only "staying in place" (working) vs "moving" (not working)
    hip_angle: float = 160                 # shoulder-hip-knee angle above this => standing; used when knees are
                                           # visible, else the box ratio below (0 = ratio only)
    stand_ratio: float = 1.8               # box height / torso length above this => standing (tuned for RTMPose-m)
    draw_pose: bool = True                 # draw skeleton + keypoints on the output video
