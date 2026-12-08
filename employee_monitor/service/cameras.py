"""cameras.yaml -> {id: Camera}."""
from dataclasses import fields
from pathlib import Path

import yaml

from ..config import Config
from .camera import Camera


def load_cameras(path):
    """Each camera: id, source, then any Config field to override for that camera (e.g. posture: false).
    Unknown keys are rejected, so a typo cannot silently fall back to a default."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Khong thay {path}. Copy cameras.example.yaml thanh cameras.yaml roi sua")
    spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    names = {f.name for f in fields(Config)}
    cams = {}
    for c in spec.get("cameras", []):
        extra = set(c) - names - {"id", "source"}
        if extra:
            raise ValueError(f"Camera {c.get('id')}: khong hieu tham so {sorted(extra)}")
        cams[str(c["id"])] = Camera(c["id"], c["source"], Config(**{k: v for k, v in c.items() if k in names}))
    return cams
