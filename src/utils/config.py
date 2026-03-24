# src/utils/config.py
"""
Centralised config loader.

All four YAML files are loaded and accessible via a single Config object.
The preprocessing section is validated through PreprocessingConfig (Pydantic
or dataclass fallback) — access it via attribute dot-notation, not dict keys.

Usage
-----
    from src.utils.config import get_config
    cfg = get_config()

    # Preprocessing — always use dot-access (validated, typed, default-safe)
    fs          = cfg.preproc.signals.target_fs       # int
    window_size = cfg.preproc.windowing.window_size   # int
    method      = cfg.preproc.normalization.method    # str
    seed        = cfg.preproc.random_seed             # int
    tr_frac     = cfg.preproc.split.train             # float

    # Other configs — dict-style (DotDict, also supports dot-access)
    model_type  = cfg.model["temporal_model"]["type"]
    ds_root     = cfg.paths["datasets"]["wesad"]["root"]
"""

from __future__ import annotations
from pathlib import Path
from typing import Any

import yaml

from src.utils.schemas import PreprocessingConfig, load_preprocessing_config


# ── DotDict for non-validated configs (model.yaml, rl.yaml, paths.yaml) ──────

class DotDict(dict):
    """dict subclass that also supports attribute-style access."""
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__   # type: ignore
    __delattr__ = dict.__delitem__   # type: ignore

    def __init__(self, data: dict):
        super().__init__({
            k: DotDict(v) if isinstance(v, dict) else v
            for k, v in data.items()
        })

    def __missing__(self, key: str):
        raise KeyError(
            f"Config key '{key}' not found. "
            f"Available keys: {list(self.keys())}"
        )


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}\n"
            "Make sure the configs/ directory is present in the project root."
        )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ── Master Config class ───────────────────────────────────────────────────────

class Config:
    """
    Holds all four project configs.

    Attributes
    ----------
    preproc : PreprocessingConfig   — validated schema, dot-access
    model   : DotDict               — model.yaml, dot/dict access
    rl      : DotDict               — rl.yaml, dot/dict access
    paths   : DotDict               — paths.yaml, dot/dict access
    """

    CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"

    def __init__(self, configs_dir: str | Path | None = None):
        base = Path(configs_dir) if configs_dir else self.CONFIGS_DIR

        # Validated preprocessing schema
        self.preproc: PreprocessingConfig = load_preprocessing_config(
            base / "preprocessing.yaml"
        )

        # Dict-style configs (validated only for presence of file)
        self.model  = DotDict(_load_yaml(base / "model.yaml"))
        self.rl     = DotDict(_load_yaml(base / "rl.yaml"))
        self.paths  = DotDict(_load_yaml(base / "paths.yaml"))

        self._base = base

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def get_dataset_root(self, name: str) -> Path:
        """Return validated Path to a dataset root directory."""
        try:
            root_str: str = self.paths["datasets"][name]["root"]
        except KeyError:
            raise KeyError(
                f"Dataset '{name}' not found in paths.yaml under datasets:. "
                f"Available: {list(self.paths['datasets'].keys())}"
            )
        p = Path(root_str)
        if not p.exists():
            raise FileNotFoundError(
                f"Dataset root for '{name}' does not exist: {p}\n"
                "Update configs/paths.yaml with the correct path."
            )
        return p

    def get_output_dir(self, key: str = "base") -> Path:
        """Return an output directory, creating it if needed."""
        try:
            rel: str = self.paths["outputs"][key]
        except KeyError:
            raise KeyError(
                f"Output key '{key}' not found in paths.yaml under outputs:. "
                f"Available: {list(self.paths['outputs'].keys())}"
            )
        p = Path(rel)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def as_dict(self) -> dict:
        """Serialise all configs to a plain dict (for JSON logging)."""
        try:
            preproc_dict = self.preproc.to_dict()
        except Exception:
            preproc_dict = {}
        return {
            "preprocessing": preproc_dict,
            "model":  dict(self.model),
            "rl":     dict(self.rl),
            "paths":  dict(self.paths),
        }


# ── Module-level singleton ────────────────────────────────────────────────────

_cfg: Config | None = None


def get_config(configs_dir: str | Path | None = None) -> Config:
    """
    Return the module-level Config singleton.
    Pass configs_dir to override the default configs/ directory.
    """
    global _cfg
    if _cfg is None or configs_dir is not None:
        _cfg = Config(configs_dir)
    return _cfg


def reset_config() -> None:
    """Force re-load on next get_config() call (useful in tests)."""
    global _cfg
    _cfg = None
