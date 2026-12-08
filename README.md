# Employee Monitor

Working / not working per person from CCTV footage. No face recognition, no fixed seats or hand-drawn zones,
works when people face away from the camera. Runs in real time on a CPU (Intel, OpenVINO).

**working** = seated, or standing still next to a monitor / laptop / keyboard
**not working** = standing or walking away from workstation equipment

## Pipeline

1. YOLO11n (OpenVINO INT8) + BoT-SORT: detect and track people, 5 analysed frames per second
2. RTMPose-m on each person box, once per second: 17 body keypoints
3. Sitting vs standing: shoulder-hip-knee angle (> 160 deg = standing); if knees are hidden, box height / torso length
4. YOLO11s: monitors / laptops / keyboards / mice, every 60 s; standing still next to one counts as working
5. Time smoothing + a new state must hold 2 s before switching

Top-down cameras: `--no-posture` (no pose; staying in place = working, moving = not working).

## Setup (Windows)

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\pip install --no-deps rtmlib==0.0.16
```

Models (not in git) are on Hugging Face, private repo `nguyenminh04/employee-monitor-models`
(needs a token with read access: `venv\Scripts\hf auth login`):

```powershell
venv\Scripts\hf download nguyenminh04/employee-monitor-models --local-dir . --exclude README.md --exclude .gitattributes
venv\Scripts\python -c "import shutil; shutil.move('rtmpose', 'models/rtmpose')"
```

Or build them yourself:

- `yolo11n.pt`, `yolo11s.pt`: downloaded automatically by Ultralytics on first use
- INT8 detector, calibrated on frames from your own cameras (best for a new site):
  `venv\Scripts\python tools\export_openvino.py videos\cam1.mp4 videos\cam2.mp4`
- RTMPose-m: download and unzip into `models/rtmpose/`:
  https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip

## Run

```powershell
venv\Scripts\python -m employee_monitor videos\cam1.mp4
venv\Scripts\python -m employee_monitor videos\topdown.mp4 --no-posture
venv\Scripts\python -m employee_monitor --help
```

Writes `outputs/pipeline/out_<name>.mp4` (boxes, states, skeletons) and `outputs/pipeline/metrics_<name>.csv`
(raw signals per person per frame), and prints seconds per state per tracker ID.

## Live service (FastAPI)

```powershell
copy cameras.example.yaml cameras.yaml      # then put the real RTSP URLs in cameras.yaml (git-ignored)
$env:MONITOR_API_KEY = "<a long random string>"
venv\Scripts\uvicorn employee_monitor.service.api:app --host 127.0.0.1 --port 8000
```

Until the CCTV is connected, the `demo` camera plays `videos/worktime.mp4` in real time, looped; the RTSP
placeholder shows `offline` and is retried every 5 s. A camera may override any `Config` field (e.g. `posture: false`).

| Endpoint | |
|---|---|
| `GET /health` | service up, number of cameras |
| `GET /cameras` | status of every camera (`online` / `offline` / `error`); source URLs are never returned |
| `GET /cameras/{id}` | people in view now (id, state, box, signals) + seconds per state for every tracker ID |
| `GET /cameras/{id}/snapshot.jpg` | latest annotated frame |
| `GET /cameras/{id}/stream.mjpg` | live view at the camera's own fps with the latest analysis (`process_fps`) drawn on every frame; open in a browser (`?key=...` when an API key is set) |

Every request needs header `X-API-Key` when `MONITOR_API_KEY` is set (browsers: `?key=`). Interactive docs at `/docs`.
Each camera loads its own models. Estimate (not yet measured with several live cameras): one i5-12400F handles
about 2–3 cameras at 5 analysed frames/s.

A minimal Vietnamese demo page is served at `/` by the same service: one **Kết nối camera** button opens the
annotated live stream (a camera picker appears when there are several cameras). When an API key is configured,
the page asks for it on the first 401 and keeps it in the browser.

## Layout

| Path | |
|---|---|
| `employee_monitor/` | `config` (all parameters), `__main__` (CLI), `video` (`run()`: file -> annotated video + CSV) |
| `employee_monitor/vision/` | image-processing logic: `monitor` (`Monitor` per frame), `posture`, `desk`, `state`, `draw`, tracker yaml |
| `employee_monitor/service/` | FastAPI live service: `camera`, `cameras`, `auth`, `api` |
| `cameras.example.yaml` | camera list template for the service |
| `tools/tune.py` | replay a metrics CSV with other thresholds against labels, no model re-run |
| `tools/export_openvino.py` | INT8 export of the detector |
| `tests/` | logic tests: `venv\Scripts\python -m tests.test_logic` |

## Licences

Ultralytics YOLO: AGPL-3.0 (commercial closed-source use needs an Ultralytics Enterprise licence).
RTMPose / rtmlib: Apache-2.0.
