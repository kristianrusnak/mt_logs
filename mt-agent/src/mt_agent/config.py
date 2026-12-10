"""Typed view of `config/default.yaml`."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"


class Models(BaseModel):
    agent: str
    summarizer: str


class LLM(BaseModel):
    temperature: float | None = 0
    reasoning_effort: str | None = "high"


class AgentCfg(BaseModel):
    max_steps: int = 5
    prompt_version: str = "default"  # "default" = newest prompt version, or a legacy version name


class TreeCfg(BaseModel):
    fan_in: int = Field(5, ge=2)  # children per parent: every `fan_in` nodes become one; a parent needs at least two
    summarizer_version: str = "summary-v1.0"  # a name from `mt_agent.tree.summary_versions`; part of every parent's producer


class SummaryCfg(BaseModel):
    confirm_above_windows: int = 200
    max_workers: int = 8


class StoreCfg(BaseModel):
    url: str = "sqlite:///mt_agent.db"


class EvalCfg(BaseModel):
    datasets: dict[str, str]
    splits_dir: str = "splits"
    holdout_fraction: float = Field(0.25, gt=0, lt=1)
    split_seed: int = 0
    results_dir: str = "eval_runs"

    def dataset_path(self, dataset: str) -> Path:
        try:
            return (REPO_ROOT / self.datasets[dataset]).resolve()
        except KeyError:
            raise ValueError(f"unknown dataset {dataset!r}; configured: {sorted(self.datasets)}") from None


class ReferenceDataset(BaseModel):
    pool: str      # full labelled pool (mt-dataset `full_not_explained.json`)
    used_ids: str  # ids already drawn for gold / production sets (mt-dataset `used_ids.json`)


class ReferenceCfg(BaseModel):
    datasets: dict[str, ReferenceDataset] = {}
    index_dir: str = "reference"
    fraction: float = Field(0.7, gt=0, le=1)  # share of the unused pool that feeds the index; the rest is kept back
    seed: int = 0

    def dataset(self, dataset: str) -> ReferenceDataset:
        try:
            return self.datasets[dataset]
        except KeyError:
            raise ValueError(f"no reference pool configured for {dataset!r}; configured: {sorted(self.datasets)}") from None

    def index_path(self, dataset: str) -> Path:
        return REPO_ROOT / self.index_dir / f"{dataset}.json"


class Config(BaseModel):
    models: Models
    llm: LLM = LLM()
    agent: AgentCfg = AgentCfg()
    windows: dict[str, int | None] = {}
    tree: TreeCfg = TreeCfg()
    summary: SummaryCfg = SummaryCfg()
    store: StoreCfg = StoreCfg()
    eval: EvalCfg
    reference: ReferenceCfg = ReferenceCfg()


def resolve_path(path: str) -> Path:
    return (REPO_ROOT / path).resolve()


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()))
