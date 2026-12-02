"""Load pipeline configs and search spaces from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ragnostic.models import PipelineConfig


def read_yaml(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    return PipelineConfig.model_validate(read_yaml(path))


def config_to_yaml(cfg: PipelineConfig) -> str:
    data = cfg.model_dump(mode="json", by_alias=True)
    return yaml.safe_dump(data, sort_keys=False)
