from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Head:
    index: int
    labels: list[str]


@dataclass(frozen=True)
class Config:
    checkpoint: Path
    checkpoint_key: str
    seed: int
    input_size: int
    projector_features: int
    mean: list[float]
    std: list[float]
    batch_size: int
    half_precision: bool
    device: str
    threshold: float
    default_head: str
    heads: dict[str, Head]


def load_config(path: Path) -> Config:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["checkpoint"] = (path.parent / raw["checkpoint"]).resolve()
    raw["heads"] = {name: Head(**head) for name, head in raw["heads"].items()}
    return Config(**raw)
