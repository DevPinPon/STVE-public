"""Paths for projects and the optional input provenance check."""

import hashlib
import json
from pathlib import Path


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def source_changed(root, clip_name, start_file):
    record = read_json(root / ".stve" / "clip_sources.json", {}).get(clip_name)
    if not record or not start_file or not Path(start_file).exists():
        return False
    return hashlib.sha1(Path(start_file).read_bytes()).hexdigest() != record["sha1"]
