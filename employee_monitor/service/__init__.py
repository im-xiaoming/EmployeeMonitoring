"""Real-time service: one background Camera per entry in cameras.yaml + a FastAPI API.

Run:  venv\\Scripts\\uvicorn employee_monitor.service.api:app --host 127.0.0.1 --port 8000
Env:  MONITOR_CAMERAS  path of the camera list (default cameras.yaml)
      MONITOR_API_KEY  if set, every request needs header X-API-Key (or ?key= for <img>/browser streams)

Modules:
  camera   Camera: grabber thread (newest frame only) + worker thread (Monitor at process_fps)
  cameras  load_cameras(): cameras.yaml -> {id: Camera}
  auth     require_key(): optional API key check
  api      FastAPI app and routes
"""
