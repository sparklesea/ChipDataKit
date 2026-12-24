"""Scalar YAML configuration. Distances use a two-unit die side."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

PLACEMENT_MODES = ("recursive_2d", "perimeter_macro", "shelf")
_MIXED_SIZES = {
    "placement_mode": "recursive_2d",
    "size_distribution": "log_uniform",
    "min_size": 0.1,
    "max_size": 6.0,
}
_CHIPDIFFUSION = {
    "placement_mode": "recursive_2d",
    "target_density": 0.82,
    "size_mode": "long_side_sq",
    "aspect_distribution": "uniform",
    "min_aspect": 0.25,
    "max_aspect": 1.0,
    "min_realized_aspect": 0.25,
    "pins_mode": "rent_binomial",
    "rent_p": 0.65,
    "max_pins": 64,
    "long_range_ratio": 0.05,
}
PRESETS = {
    "chipdiffusion_v1": {
        **_CHIPDIFFUSION,
        "num_nodes": 400,
        "min_size": 0.02,
        "max_size": 0.90,
        "size_scale": 0.08,
        "rent_k": 128.0,
        "decay_scale_range": (0.08, 0.45),
        "edge_probability": 0.49,
    },
    "chipdiffusion_v2": {
        **_CHIPDIFFUSION,
        "num_nodes": 1600,
        "min_size": 0.01,
        "max_size": 0.45,
        "size_scale": 0.04,
        "rent_k": 315.0,
        "decay_scale_range": (0.04, 0.25),
        "edge_probability": 0.47,
    },
    "small_v1": {**_MIXED_SIZES, "num_nodes": 128, "target_density": 0.60},
    "medium_v2": {**_MIXED_SIZES, "num_nodes": 512, "target_density": 0.72},
    "large_2k": {**_MIXED_SIZES, "num_nodes": 2048, "target_density": 0.80},
    "mixed_macro_cell": {
        "placement_mode": "perimeter_macro",
        "num_nodes": 1024,
        "macro_ratio": 0.04,
        "target_density": 0.78,
        "row_height": 1 / 32,
        "site_width": 1 / 1024,
    },
}
EVENTS = ("add", "delete", "replace", "resize", "rewire")


class _Yaml:
    """Flat YAML mappings with scalar fields and flow lists, without PyYAML."""

    def save_yaml(self, path):
        Path(path).write_text("".join(f"{k}: {json.dumps(v)}\n" for k, v in asdict(self).items()))

    @classmethod
    def from_yaml(cls, path):
        raw = Path(path).read_text().strip()
        if raw.startswith("{"):
            return cls(**json.loads(raw))
        values = {}
        for line in raw.splitlines():
            line = line.split("#", 1)[0].strip()
            if not line or line in ("---", "..."):
                continue
            key, value = map(str.strip, line.split(":", 1))
            if not value or key in values:
                raise ValueError(f"Missing or duplicate field {key}")
            if value.startswith("[") and value.endswith("]"):
                values[key] = [x.strip().strip("\"'") for x in value[1:-1].split(",") if x.strip()]
            else:
                try:
                    values[key] = json.loads(value)
                except ValueError:
                    try:
                        values[key] = float(value)
                    except ValueError:
                        values[key] = value.strip("\"'")
        return cls(**values)

    load_yaml = from_yaml
    to_yaml = save_yaml


@dataclass
class LayoutGenConfig(_Yaml):
    """Size weights and aspects are sampled before placement. Zero pitch disables snapping."""

    num_nodes: int = 128
    target_density: float = 0.70
    macro_ratio: float = 0.0
    macro_area_scale: float = 12.0
    macro_clearance: float = 0.002
    size_distribution: str = "clipped_exp"
    aspect_distribution: str = "log_uniform"
    min_size: float = 0.35
    max_size: float = 3.0
    min_aspect: float = 0.5
    max_aspect: float = 2.5
    row_height: float = 0.0
    site_width: float = 0.0
    jitter: float = 0.75
    rent_k: float = 4.0
    rent_p: float = 0.55
    max_pins: int = 32
    interior_pin_ratio: float = 0.0
    distance_metric: str = "l1"
    edge_decay: str = "exponential"
    edge_probability: float = 0.35
    decay_scale: float | None = None
    cutoff_radius: float | None = None
    long_range_ratio: float = 0.07
    seed: int = 42
    placement_mode: str = "recursive_2d"
    size_mode: str = "area"
    size_scale: float | None = None
    min_realized_aspect: float = 0.0
    pins_mode: str = "rent_mean"
    decay_scale_range: tuple[float, float] | None = None

    @classmethod
    def preset(cls, name, **overrides):
        return cls(**(PRESETS[name] | overrides))

    from_preset = preset

    def __post_init__(self):
        if self.placement_mode not in PLACEMENT_MODES:
            raise ValueError(f"placement_mode must be one of {PLACEMENT_MODES}")
        if self.size_mode not in ("area", "long_side_sq"):
            raise ValueError("Invalid size_mode")
        if self.pins_mode not in ("rent_mean", "rent_binomial"):
            raise ValueError("Invalid pins_mode")
        if self.decay_scale_range is not None:
            # JSON arrays and YAML flow lists both round-trip as numeric tuples.
            if not isinstance(self.decay_scale_range, (list, tuple)) or len(self.decay_scale_range) != 2:
                raise ValueError("Expected a decay scale range")
            low, high = map(float, self.decay_scale_range)
            if not 0 < low <= high < math.inf:
                raise ValueError("Invalid decay scale range")
            self.decay_scale_range = (low, high)
        if not all(math.isfinite(v) for v in vars(self).values() if isinstance(v, float)):
            raise ValueError("Nonfinite parameter")
        if self.num_nodes < 2 or self.max_pins < 2 or self.seed < 0:
            raise ValueError("Need at least two cells, two pins per cell and a nonnegative seed")
        if not 0 < self.target_density <= 0.90:
            raise ValueError("target_density must be in (0, 0.90]")
        if (
            not all(
                0 <= p <= 1
                for p in (
                    self.macro_ratio,
                    self.jitter,
                    self.rent_p,
                    self.interior_pin_ratio,
                    self.edge_probability,
                    self.min_realized_aspect,
                )
            )
            or not 0 <= self.long_range_ratio < 1
        ):
            raise ValueError("Invalid probability or ratio")
        if min(self.site_width, self.row_height, self.macro_clearance) < 0:
            raise ValueError("Negative grid or clearance")
        if any(
            v is not None and v <= 0
            for v in (
                self.decay_scale,
                self.cutoff_radius,
                self.macro_area_scale,
                self.rent_k,
                self.size_scale,
            )
        ):
            raise ValueError("Scales must be positive")
        for dist, lo, hi in [
            (self.size_distribution, self.min_size, self.max_size),
            (self.aspect_distribution, self.min_aspect, self.max_aspect),
        ]:
            if dist not in ("uniform", "clipped_exp", "log_uniform") or not 0 < lo <= hi:
                raise ValueError("Invalid distribution or range")
        if self.distance_metric.lower() not in ("l1", "l2") or self.edge_decay not in (
            "linear",
            "exponential",
        ):
            raise ValueError("Invalid distance or decay")


@dataclass
class EcoConfig(_Yaml):
    num_events: int = 5
    event_types: tuple[str, ...] = EVENTS
    sequential: bool = True
    seed: int = 17

    def __post_init__(self):
        self.event_types = tuple(self.event_types)
        if (
            self.num_events < 1
            or not self.event_types
            or set(self.event_types) - set(EVENTS)
            or self.seed < 0
        ):
            raise ValueError("Invalid ECO sequence")
