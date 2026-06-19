from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class APIConfig:
    host: str = "0.0.0.0"
    port: int = 8080
    reload: bool = False


@dataclass
class ForesightConfig:
    default_freq: str = "D"
    default_confidence: float = 0.90
    min_history: int = 30
    calibration_fraction: float = 0.20
    ensemble_weights: List[float] = field(default_factory=lambda: [0.34, 0.33, 0.33])
    max_horizon_days: int = 365
    output_namespace: str = "delta_foresight"
    mlflow_experiment: str = "/delta-foresight/forecasts"
    log_level: str = "INFO"
    api: APIConfig = field(default_factory=APIConfig)


_config: Optional[ForesightConfig] = None


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return raw.get("delta_foresight", {})


def get_config() -> ForesightConfig:
    global _config
    if _config is not None:
        return _config

    env_cfg = os.environ.get("FORESIGHT_CONFIG", "")
    search_paths = [
        Path(env_cfg) if env_cfg else None,
        Path.cwd() / "foresight.yaml",
        Path.home() / ".foresight.yaml",
    ]

    raw: dict = {}
    for p in search_paths:
        if p is not None and p.is_file():
            raw = _load_yaml(p)
            break

    api_raw = raw.pop("api", {})
    api_cfg = APIConfig(**{k: v for k, v in api_raw.items() if hasattr(APIConfig, k)})
    cfg = ForesightConfig(
        **{k: v for k, v in raw.items() if k != "api" and hasattr(ForesightConfig, k)},
        api=api_cfg,
    )
    _config = cfg
    return _config


def reset_config() -> None:
    global _config
    _config = None
