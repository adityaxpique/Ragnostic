"""Load pipeline configs and search spaces from YAML; expand a space into configs.

A search space has the same fields as a pipeline config, but:

* any leaf may be a list of values -> cartesian product (``top_k: [4, 6, 8]``);
* a section may be a list of alternatives, each of which may itself contain list leaves
  (``chunker: [{type: recursive, size: [400, 700]}, {type: markdown_heading, size: 600}]``);
* ``exclude`` lists partial configs (dotted paths) to drop, e.g.
  ``{reranker.type: none, top_k: 8}``;
* fields not given are taken from the baseline config.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from ragnostic.models import PipelineConfig

SECTIONS = (
    "chunker",
    "embedder",
    "retriever",
    "reranker",
    "top_k",
    "context_budget_tokens",
    "generator",
)


class Objective(BaseModel):
    type: Literal["constrained", "weighted"] = "constrained"
    metric: str = "recall@5"
    max_context_tokens: float | None = None  # constraint on mean context tokens
    # Ties on the metric are common (many configs retrieve the same chunks). Break them on
    # a deterministic cost; latency is machine noise at this scale (see D-039).
    tie_break: str = "mean_context_tokens"
    weights: dict[str, float] = Field(
        default_factory=lambda: {"recall@5": 1.0, "mrr": 0.5, "context_tokens": 0.2}
    )


class HalvingSettings(BaseModel):
    fractions: list[float] = Field(default_factory=lambda: [0.3, 0.6, 1.0])
    keep: float = 1 / 3
    seed: int = 7


class SearchSpace(BaseModel):
    name: str = "space"
    sections: dict[str, Any] = Field(default_factory=dict)
    exclude: list[dict[str, Any]] = Field(default_factory=list)
    objective: Objective = Field(default_factory=Objective)
    halving: HalvingSettings = Field(default_factory=HalvingSettings)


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


def load_space(path: str | Path) -> SearchSpace:
    data = read_yaml(path)
    unknown = set(data) - set(SECTIONS) - {"name", "exclude", "objective", "halving"}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    return SearchSpace(
        name=data.get("name", Path(path).stem),
        sections={k: data[k] for k in SECTIONS if k in data},
        exclude=data.get("exclude", []) or [],
        objective=Objective.model_validate(data.get("objective", {}) or {}),
        halving=HalvingSettings.model_validate(data.get("halving", {}) or {}),
    )


# --------------------------------------------------------------------------- expansion


def expand_leaves(value: Any) -> list[Any]:
    """Expand list-valued leaves of a dict into the cartesian product of dicts."""
    if not isinstance(value, dict):
        return value if isinstance(value, list) else [value]
    keys = list(value)
    options = [expand_leaves(value[k]) for k in keys]
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*options)]


def section_alternatives(value: Any) -> list[Any]:
    """A section's alternatives: a list of alternatives, each possibly with list leaves."""
    if isinstance(value, list):
        out: list[Any] = []
        for alt in value:
            out.extend(expand_leaves(alt) if isinstance(alt, dict) else [alt])
        return out
    return expand_leaves(value)


def _get(data: dict[str, Any], dotted: str) -> Any:
    cur: Any = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def is_excluded(cfg: PipelineConfig, rules: list[dict[str, Any]]) -> bool:
    data = cfg.model_dump(mode="json", by_alias=True)
    return any(all(_get(data, k) == v for k, v in rule.items()) for rule in rules)


def expand_space(space: SearchSpace, baseline: PipelineConfig) -> list[PipelineConfig]:
    """All distinct, valid configs in the space (deduplicated by config hash)."""
    base = baseline.model_dump(mode="json", by_alias=True)
    names = [s for s in SECTIONS if s in space.sections]
    alternatives = [section_alternatives(space.sections[s]) for s in names]
    seen: set[str] = set()
    configs: list[PipelineConfig] = []
    for combo in itertools.product(*alternatives):
        data = dict(base)
        data.update(dict(zip(names, combo, strict=True)))
        try:
            cfg = PipelineConfig.model_validate(data)
        except ValidationError:
            continue  # e.g. overlap >= size; invalid combinations are skipped
        if is_excluded(cfg, space.exclude):
            continue
        h = cfg.config_hash()
        if h in seen:
            continue
        seen.add(h)
        configs.append(cfg.model_copy(update={"name": cfg.short_label()}))
    return configs
