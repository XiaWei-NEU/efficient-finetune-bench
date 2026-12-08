"""Load the shared config and overlay one method-specific config."""
from __future__ import annotations

from pathlib import Path

import yaml

from . import METHODS

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_config(method: str, config_dir: Path | str = CONFIG_DIR) -> dict:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    config_dir = Path(config_dir)
    with open(config_dir / "common.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(config_dir / f"{method}.yaml") as f:
        cfg.update(yaml.safe_load(f))
    if cfg.get("method") != method:
        raise ValueError(f"configs/{method}.yaml must set method: {method}")
    return cfg


def load_common(config_dir: Path | str = CONFIG_DIR) -> dict:
    with open(Path(config_dir) / "common.yaml") as f:
        return yaml.safe_load(f)
