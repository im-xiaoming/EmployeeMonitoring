"""Logic tests that need no model or video.  Run: venv\\Scripts\\python -m tests.test_logic  (or pytest)"""
import numpy as np

from employee_monitor.config import Config
from employee_monitor.vision.desk import near_any
from employee_monitor.vision.posture import hip_angle, stand_vote
from employee_monitor.vision.state import Track, not_working_vote

CFG = Config(stand_ratio=2.5, hold_sec=1.0, desk=True, desk_max_speed=0.2)


def test_stand_vote():
    v = lambda r, cut=False: stand_vote(r, cut, CFG)
    assert v(None) is None and v(1.7) == 0 and v(3.3) == 1
    assert v(1.5, cut=True) is None and v(3.0, cut=True) == 1  # clipped: only "standing" can be concluded


def test_hip_angle():
    kps = np.zeros((17, 2))
    conf = np.ones(17)
    kps[[5, 6]], kps[[11, 12]] = [0, 0], [0, 10]
    kps[[13, 14]] = [0, 20]                        # straight line -> 180 deg, standing
    assert abs(hip_angle(kps, conf) - 180) < 1e-6
    kps[[13, 14]] = [10, 10]                       # thigh horizontal -> 90 deg, sitting
    assert abs(hip_angle(kps, conf) - 90) < 1e-6
    cfg = Config(hip_angle=160, stand_ratio=2.5)
    assert stand_vote(3.0, False, cfg, hip=90.0) == 0      # hip angle overrides the box ratio
    assert stand_vote(1.5, False, cfg, hip=175.0) == 1
    conf[13] = 0.1
    assert hip_angle(kps, conf) is None            # knee unsure -> no angle


def test_not_working_vote():
    nw = lambda pose, desk=False, speed=0.0: not_working_vote(pose, desk, speed, CFG)
    assert nw(None) is None and nw(1) == 1.0 and nw(0) == 0.0
    assert nw(1, desk=True) == 0.0               # standing still next to a monitor -> working
    assert nw(1, desk=True, speed=0.5) == 1.0    # walking past a desk -> still not working
    assert nw(1, desk=True, speed=None) == 1.0   # speed not measured yet -> desk not credited


def test_top_down_vote():
    cfg = Config(posture=False, desk_max_speed=0.2)
    nw = lambda speed: not_working_vote(1, False, speed, cfg)  # pose ignored
    assert nw(None) is None and nw(0.05) == 0.0 and nw(0.5) == 1.0


def test_near_any():
    objs = np.array([[100, 100, 150, 140]], dtype=float)
    assert near_any(np.array([160, 50, 200, 300]), objs, 0.3)       # 10 px gap, widened by 12 px -> near
    assert not near_any(np.array([200, 50, 240, 300]), objs, 0.3)   # 50 px gap -> far
    assert not near_any(np.array([160, 50, 200, 300]), np.zeros((0, 4)), 0.3)


def test_track_speed():
    tr = Track()
    assert tr.speed(0.0, [0, 0, 10, 100]) is None
    assert abs(tr.speed(1.0, [50, 0, 60, 100]) - 0.5) < 1e-9  # moved 50 px in 1 s, box 100 px tall -> 0.5


def test_kps_follow_box():
    tr = Track()
    tr.set_kps(np.array([0, 0, 10, 20.]), np.array([[5, 10.]]), np.array([0.9]))
    box = np.array([100, 100, 120, 140.])  # moved and grew 2x
    assert np.allclose(box[:2] + tr.kps_rel * (box[2:] - box[:2]), [[110, 120]])
    tr.set_kps(box, None, None)
    assert tr.kps_rel is None

def test_track_hysteresis():
    tr = Track()
    assert tr.update(0, None, 0.1, CFG) == "?"
    assert tr.update(0.1, 0, 0.1, CFG) == "working"
    assert tr.update(0.2, 1, 0.1, CFG) == "working"  # a single noisy frame does not switch state
    states = [tr.update(0.3 + k / 10, 1, 0.1, CFG) for k in range(20)]
    assert states[0] == "working" and states[-1] == "not working", states


def test_load_cameras():
    import tempfile
    from pathlib import Path
    from employee_monitor.service.cameras import load_cameras
    d = Path(tempfile.mkdtemp())
    (d / "ok.yaml").write_text("cameras:\n  - id: a\n    source: rtsp://x/1\n    posture: false\n")
    cams = load_cameras(d / "ok.yaml")
    assert list(cams) == ["a"] and cams["a"].cfg.posture is False and not cams["a"].is_file
    (d / "bad.yaml").write_text("cameras:\n  - id: a\n    source: x.mp4\n    postur: false\n")
    try:
        load_cameras(d / "bad.yaml")
        assert False, "typo in a camera option must be rejected"
    except ValueError:
        pass


def test_presets():
    from employee_monitor.service.camera import Camera
    assert Camera("a", "x.mp4", Config(posture=False)).mode == "topdown"   # mode follows cameras.yaml settings
    cam = Camera("a", "x.mp4", Config(posture=False), mode="worksight")
    assert cam.cfg.activity and not cam.cfg.posture and not cam.base_cfg.activity
    assert Camera("a", "x.mp4", Config(posture=False), mode="baseline").cfg.posture


def test_config_validation():
    from fastapi import HTTPException
    from employee_monitor.service.api import EDITABLE, check_value
    f = {x.name: x for x in EDITABLE}
    assert "detector" not in f and "posture" not in f  # model paths / mode keys are not editable over HTTP
    assert check_value(f["imgsz"], 1280) == 1280 and check_value(f["desk"], False) is False
    assert check_value(f["activity_working"], "working, walking") == "working,walking"
    for name, bad in [("activity_working", "working,party"), ("activity_working", ""), ("imgsz", 1000), ("kp_conf", 2), ("desk", 1), ("hold_sec", float("inf")), ("hold_sec", True)]:
        try:
            check_value(f[name], bad)
            raise AssertionError(f"{name}={bad} accepted")
        except HTTPException:
            pass


def test_drop_nested():
    import numpy as np
    from employee_monitor.vision.monitor import drop_nested
    boxes = np.array([[0, 0, 100, 200], [40, 0, 100, 60], [300, 0, 400, 200], [350, 0, 450, 200]], float)
    conf = np.array([0.9, 0.95, 0.8, 0.7])
    # head box inside body box: the lower-confidence body box goes; side-by-side people (50% overlap) both stay
    assert drop_nested(boxes, conf, 0.8).tolist() == [False, True, True, True]
    assert drop_nested(boxes, conf, 0).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("tests ok")
