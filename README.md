# Employee Monitor

Working / not working per person from CCTV footage. No face recognition, no fixed seats or hand-drawn zones,
works when people face away from the camera. Runs in real time on a CPU (Intel, OpenVINO).

**working** = seated, or standing still next to a monitor / laptop / keyboard
**not working** = standing or walking away from workstation equipment

## Pipeline

1. YOLO11n (OpenVINO INT8) + BoT-SORT: detect and track people, 5 analysed frames per second
   Duplicate detections of one person (a head box inside a full-body box, which NMS misses) are removed:
   the lower-confidence box of a pair goes when 80% of the smaller box lies inside the other (`overlap`).
2. RTMPose-m on each person box, once per second: 17 body keypoints
3. Sitting vs standing: shoulder-hip-knee angle (> 160 deg = standing); if knees are hidden, box height / torso length
4. YOLO11s: monitors / laptops / keyboards / mice, every 60 s; standing still next to one counts as working
5. Time smoothing (EMA) + a new state must hold 2 s before switching. Tried instead on worktime: a two-state Hidden
   Markov Model (best 90.3%) and particle filters (best 92.6%, i.e. only a tie, with the same 2 s hold) vs 92.6%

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

| `GET /presets` | analysis methods: `baseline`, `topdown`, `worksight` |
| `POST /cameras/{id}/mode?mode=...` | restart a source with another method |
| `POST /sources/upload?filename=...&mode=...` | raw video bytes in the body; played in real time and looped (max 2 GB, kept in `uploads/`) |
| `POST /sources/webcam?index=0&mode=...` | a webcam on the machine running the service |
| `GET /cameras/{id}/config` | the source's editable settings (value, original, default, limits, help text) |
| `POST /cameras/{id}/config` | JSON `{"field": value, "mode": "worksight"}` (`mode` optional); validated, then the source restarts. Kept until the service restarts |
| `DELETE /cameras/{id}` | remove an upload (its file is deleted) or a webcam |

The dashboard at `/` (white, English) has three tabs: **CCTV camera** (from `cameras.yaml`), **Upload video** and
**Webcam**, plus a **Method** picker. The **Settings** page picks the method per source and shows the settings shared by all methods
plus the chosen method's own (`METHOD_FIELDS` in `config/methods.py`); for WorkSight that is the re-label interval, the
minimum confidence and which activities count as working. Help text comes from the comments in `config/`. Model files and the device are set only in `cameras.yaml`
(loading a model path sent over HTTP could run code). At most 4 uploads/webcams run at once, since each loads its own models.
When an API key is configured, the page asks for it on the first 401 and keeps it in the browser.

**WorkSight method** (optional): [MMMJavid/WorkSight-Activity-MViT](https://huggingface.co/MMMJavid/WorkSight-Activity-MViT),
an MViT-v2-S clip classifier (working / using_phone / sitting_idle / sleeping / eating / walking), trained on
Charades home videos. **License CC BY-NC 4.0: non-commercial use only.** Download it once:

```powershell
venv\Scripts\hf download MMMJavid/WorkSight-Activity-MViT model.safetensors config.json --local-dir models/worksight
```

WorkSight alone decides the state (no pose, no desk): working -> working, anything else -> not working; an uncertain
label keeps the previous state. One pass takes ~1.3 s on CPU (i5-12400F) beside the detector, so labels refresh every few seconds.
On worktime at live speed it decides 71% of labelled people with 96.6% agreement (baseline: 82% / 92.6%).
OpenVINO FP32, INT8 quantization, batching and thread counts gave no speed-up.
Not yet evaluated against the worktime labels.

## Layout

| Path | |
|---|---|
| `employee_monitor/config/` | parameters, one file per group: `detection`, `posture`, `smoothing`, `workstation`, `activity`, `methods` |
| `employee_monitor/` | `__main__` (CLI), `video` (`run()`: file -> annotated video + CSV) |
| `employee_monitor/vision/` | image-processing logic: `monitor` (`Monitor` per frame), `posture`, `desk`, `state`, `activity` (WorkSight), `draw`, tracker yaml |
| `employee_monitor/service/` | FastAPI live service: `camera`, `cameras`, `auth`, `api`, `static/` (dashboard) |
| `cameras.example.yaml` | camera list template for the service |
| `tools/tune.py` | replay a metrics CSV with other thresholds against labels, no model re-run |
| `tools/export_openvino.py` | INT8 export of the detector |
| `tests/` | logic tests: `venv\Scripts\python -m tests.test_logic` |

## Licences

Ultralytics YOLO: AGPL-3.0 (commercial closed-source use needs an Ultralytics Enterprise licence).
RTMPose / rtmlib: Apache-2.0.
WorkSight MViT (optional method): CC BY-NC 4.0, non-commercial only.
