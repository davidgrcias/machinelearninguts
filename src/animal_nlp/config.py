from __future__ import annotations
import yaml
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass
class Config:
    raw: Dict[str, Any]

    @property
    def random_seed(self) -> int:
        return int(self.raw.get("random_seed", 42))

    @property
    def paths(self) -> Dict[str, Any]:
        return self.raw.get("paths", {})

    @property
    def training(self) -> Dict[str, Any]:
        return self.raw.get("training", {})

    @property
    def text(self) -> Dict[str, Any]:
        return self.raw.get("text", {})

    @property
    def prediction(self) -> Dict[str, Any]:
        return self.raw.get("prediction", {})

    @property
    def service(self) -> Dict[str, Any]:
        return self.raw.get("service", {})

    @property
    def tag_processing(self) -> Dict[str, Any]:
        return self.raw.get("tag_processing", {})

    @property
    def validation(self) -> Dict[str, Any]:
        return self.raw.get("validation", {})


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Config(raw=data)

__all__ = ["Config", "load_config"]
