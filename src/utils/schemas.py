# src/utils/schemas.py
"""
Configuration Schemas
=====================
Provides validated, dot-accessible config objects for preprocessing.yaml.

Three runtime paths (auto-detected at import):
  1. Pydantic v2 installed    → full validation + descriptive errors
  2. Pydantic v1 installed    → full validation + descriptive errors
  3. Neither installed         → plain Python classes with defaults (no pip needed)

In all cases the public API is identical:
    cfg = load_preprocessing_config("configs/preprocessing.yaml")
    cfg.signals.target_fs          # int
    cfg.windowing.window_size      # int
    cfg.normalization.method       # str
    cfg.split.train                # float
    cfg.random_seed                # int
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Any

import yaml


# ─────────────────────────────────────────────────────────────────────────────
# Detect pydantic availability
# ─────────────────────────────────────────────────────────────────────────────

_PYDANTIC_VERSION: int = 0   # 0=none, 1=v1, 2=v2

try:
    import pydantic as _pyd
    _ver = tuple(int(x) for x in _pyd.VERSION.split(".")[:2])
    _PYDANTIC_VERSION = 2 if _ver[0] >= 2 else 1
except ImportError:
    pass


# ─────────────────────────────────────────────────────────────────────────────
# Plain-Python fallback classes (no pydantic)
# ─────────────────────────────────────────────────────────────────────────────

class _Base:
    """Tiny base that makes all subclasses printable and dict-serialisable."""
    def __repr__(self) -> str:
        attrs = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items())
        return f"{self.__class__.__name__}({attrs})"

    def to_dict(self) -> dict:
        result = {}
        for k, v in self.__dict__.items():
            result[k] = v.to_dict() if isinstance(v, _Base) else v
        return result


class SignalsConfig(_Base):
    """Sensor sampling and canonical signal column names."""
    def __init__(
        self,
        target_fs: int = 32,
        signal_columns: Optional[List[str]] = None,
    ):
        self.target_fs: int = int(target_fs)
        self.signal_columns: List[str] = signal_columns or [
            "ecg", "ppg", "respiration", "temperature",
            "spo2", "heart_rate", "acc_x", "acc_y", "acc_z",
        ]


class WindowingConfig(_Base):
    """Sliding-window segmentation parameters."""
    def __init__(
        self,
        window_size: int   = 256,
        stride:      int   = 64,
        min_valid_ratio: float = 0.7,
    ):
        self.window_size:     int   = int(window_size)
        self.stride:          int   = int(stride)
        self.min_valid_ratio: float = float(min_valid_ratio)


class NormalizationConfig(_Base):
    """Feature normalisation strategy."""
    _ALLOWED = {"zscore", "minmax", "robust"}

    def __init__(self, method: str = "zscore", fit_on: str = "train"):
        if method not in self._ALLOWED:
            raise ValueError(
                f"normalization.method must be one of {self._ALLOWED}, got '{method}'"
            )
        self.method: str = method
        self.fit_on: str = fit_on


class SplitConfig(_Base):
    """Train / validation / test split ratios."""
    def __init__(
        self,
        train:    float = 0.70,
        val:      float = 0.15,
        test:     float = 0.15,
        split_by: str   = "subject",
    ):
        total = float(train) + float(val) + float(test)
        if abs(total - 1.0) > 0.02:
            raise ValueError(
                f"split.train + split.val + split.test must sum to ~1.0, got {total:.3f}"
            )
        self.train:    float = float(train)
        self.val:      float = float(val)
        self.test:     float = float(test)
        self.split_by: str   = split_by


class Mimic3VitalConfig(_Base):
    """ITEMID lists for each MIMIC-III vital sign."""
    def __init__(self, vital_itemids: Optional[dict] = None):
        ids = vital_itemids or {}
        self.heart_rate:    List[int] = ids.get("heart_rate",    [211, 220045])
        self.spo2:          List[int] = ids.get("spo2",          [646, 220277])
        self.resp_rate:     List[int] = ids.get("resp_rate",     [615, 618, 220210])
        self.temperature_c: List[int] = ids.get("temperature_c", [223762])
        self.temperature_f: List[int] = ids.get("temperature_f", [223761])
        self.bp_systolic:   List[int] = ids.get("bp_systolic",   [51, 442, 455, 6701, 220179, 220050])
        self.bp_diastolic:  List[int] = ids.get("bp_diastolic",  [8368, 8440, 8441, 8555, 220180, 220051])

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


class Mimic3Config(_Base):
    def __init__(self, vital_itemids: Optional[dict] = None):
        self.vital_itemids = Mimic3VitalConfig(vital_itemids)


class PreprocessingConfig(_Base):
    """
    Master preprocessing configuration — loaded from preprocessing.yaml.

    Dot-access examples (used in prepare_data.py):
        cfg.signals.target_fs
        cfg.windowing.window_size
        cfg.windowing.stride
        cfg.windowing.min_valid_ratio
        cfg.normalization.method
        cfg.split.train
        cfg.split.val
        cfg.random_seed
    """

    def __init__(
        self,
        signals:       Optional[dict] = None,
        windowing:     Optional[dict] = None,
        normalization: Optional[dict] = None,
        split:         Optional[dict] = None,
        random_seed:   int            = 42,
        mimic3:        Optional[dict] = None,
        # Legacy / flat keys — silently absorbed so old YAMLs don't crash
        **_ignored: Any,
    ):
        self.signals       = SignalsConfig(**(signals or {}))
        self.windowing     = WindowingConfig(**(windowing or {}))
        self.normalization = NormalizationConfig(**(normalization or {}))
        self.split         = SplitConfig(**(split or {}))
        self.random_seed   = int(random_seed)
        self.mimic3        = Mimic3Config(
            vital_itemids=(mimic3 or {}).get("vital_itemids")
        )

    @classmethod
    def from_dict(cls, data: dict) -> "PreprocessingConfig":
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PreprocessingConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)


# ─────────────────────────────────────────────────────────────────────────────
# Optionally wrap with Pydantic for richer validation when available
# ─────────────────────────────────────────────────────────────────────────────
# NOTE: The plain-Python classes above are always defined and are the
# authoritative runtime types.  When pydantic is available we additionally
# run a pydantic parse for early, descriptive error messages, then
# construct the plain class from the validated data.  This keeps the
# dot-access API identical regardless of pydantic being installed.


def _pydantic_validate(data: dict) -> dict:
    """Run pydantic validation; return data dict on success, raise on error."""
    if _PYDANTIC_VERSION == 0:
        return data

    if _PYDANTIC_VERSION >= 2:
        from pydantic import BaseModel, Field, field_validator, model_validator
        from typing import Any as _Any

        class _Signals(BaseModel):
            target_fs: int = 32
            signal_columns: List[str] = Field(default_factory=lambda: [
                "ecg","ppg","respiration","temperature","spo2",
                "heart_rate","acc_x","acc_y","acc_z",
            ])

        class _Windowing(BaseModel):
            window_size:     int   = Field(256, ge=4)
            stride:          int   = Field(64,  ge=1)
            min_valid_ratio: float = Field(0.7, ge=0.0, le=1.0)

        class _Norm(BaseModel):
            method: str = "zscore"
            fit_on: str = "train"
            @field_validator("method")
            @classmethod
            def _chk(cls, v):
                if v not in ("zscore","minmax","robust"):
                    raise ValueError(f"method must be zscore|minmax|robust, got '{v}'")
                return v

        class _Split(BaseModel):
            train: float = 0.70
            val:   float = 0.15
            test:  float = 0.15
            split_by: str = "subject"
            @model_validator(mode="after")
            def _sum(self):
                if abs(self.train + self.val + self.test - 1.0) > 0.02:
                    raise ValueError("train+val+test must sum to ~1.0")
                return self

        class _Root(BaseModel):
            signals:       _Signals  = Field(default_factory=_Signals)
            windowing:     _Windowing= Field(default_factory=_Windowing)
            normalization: _Norm     = Field(default_factory=_Norm)
            split:         _Split    = Field(default_factory=_Split)
            random_seed:   int       = 42
            mimic3:        dict      = Field(default_factory=dict)

        _Root(**{k: v for k, v in data.items()
                 if k in _Root.model_fields})
        # validation passed — return original data for plain class
        return data

    else:  # pydantic v1
        from pydantic import BaseModel, Field, validator  # type: ignore

        class _Signals(BaseModel):
            target_fs: int = 32
            signal_columns: List[str] = []

        class _Windowing(BaseModel):
            window_size:     int   = 256
            stride:          int   = 64
            min_valid_ratio: float = 0.7

        class _Root(BaseModel):
            signals:       _Signals   = Field(default_factory=_Signals)
            windowing:     _Windowing = Field(default_factory=_Windowing)
            random_seed:   int        = 42

        _Root(**{k: v for k, v in data.items()
                 if k in _Root.__fields__})
        return data


# ─────────────────────────────────────────────────────────────────────────────
# Public loader
# ─────────────────────────────────────────────────────────────────────────────

def load_preprocessing_config(path: str | Path) -> PreprocessingConfig:
    """
    Load, (optionally pydantic-validate), and return a PreprocessingConfig.

    All fields have safe defaults — missing YAML keys never cause KeyError.
    Schema violations raise descriptive ValueError at startup.

    Parameters
    ----------
    path : path to preprocessing.yaml

    Returns
    -------
    PreprocessingConfig with dot-access to all fields.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"preprocessing.yaml not found at: {p}\n"
            f"Expected location: {p.resolve()}"
        )

    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    # Pydantic validation pass (when available) — raises descriptive errors
    validated = _pydantic_validate(raw)

    # Construct plain-Python config object (always)
    return PreprocessingConfig.from_dict(validated)
