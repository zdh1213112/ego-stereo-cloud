"""Resolve the two local checkpoints without requiring a particular checkout path."""

import hashlib
import os
from pathlib import Path

from . import ROOT

FFS = Path("ffs/model_best_bp2_serialize.pth")
GLOVE = Path("yolo/2.0_glove_25110_1204_960_best.pt")


def model_path(relative):
    directory = os.environ.get("EGO_MODELS_DIR") or ROOT / "models"
    return Path(directory).expanduser() / relative


def require_file(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"未找到权重 {path}。请按 README 放置权重或设置 EGO_MODELS_DIR。"
        )
    return path


def verify(relative):
    manifest = ROOT / "models/SHA256SUMS"
    sums = {
        name: digest
        for digest, name in (
            line.split(maxsplit=1)
            for line in manifest.read_text().splitlines()
            if line.strip()
        )
    }
    path = require_file(model_path(relative))
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != sums[(Path("models") / relative).as_posix()]:
        raise ValueError(f"SHA256 不匹配，请核对权重版本或重新复制文件 {path}")
    return path
