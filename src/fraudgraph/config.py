"""Configuration loader for FraudGraph AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML pipeline configuration with project-root fallback resolution."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute() and not path.exists():
        repo_root = Path(__file__).resolve().parents[2]
        candidate = repo_root / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML config structure in {path}")
    return cfg


def resolve_repo_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the current working directory."""
    path = Path(relative_or_abs)
    return path if path.is_absolute() else Path.cwd() / path
