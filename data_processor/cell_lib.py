"""Standard cell CSV reader. Positive IDs follow sorted cell names."""

import csv
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Cell:
    name: str
    bool_expr: str
    truth_table: str
    area: float
    pin_delays: tuple[float, ...]
    type_id: int

    @property
    def delay_stats(self):
        delays = self.pin_delays or (0.0,)
        return min(delays), sum(delays) / len(delays), max(delays)

    def features(self):
        """Type, area, input delay count, minimum, mean and maximum delay."""
        return np.array(
            [self.type_id, self.area, len(self.pin_delays), *self.delay_stats], dtype=np.float32
        )


class CellLibrary(Mapping):
    def __init__(self, cells):
        self._cells = {cell.name: cell for cell in cells}

    def __getitem__(self, name):
        return self._cells[name]

    def __iter__(self):
        return iter(self._cells)

    def __len__(self):
        return len(self._cells)

    def feature_vector(self, name):
        return self[name].features()

    def summary(self):
        areas = [c.area for c in self.values()] or [0.0]
        total = sum(areas)
        return dict(
            cell_count=len(self),
            area_min=min(areas),
            area_max=max(areas),
            area_mean=total / len(areas),
            area_total=total,
        )

    @classmethod
    def from_csv(cls, path):
        rows = {}
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            for line, fields in enumerate(csv.reader(stream, skipinitialspace=True), 1):
                row = [f.strip() for f in fields]
                if not any(row) or row[0].lower() == "cell_name":
                    continue
                if len(row) < 4 or not row[0]:
                    raise ValueError(f"{path}:{line}: malformed cell")
                name, expr, table, area_text, *rest = row
                delays = tuple(float(x) for x in rest if x)
                area = float(area_text)
                if not np.isfinite([area, *delays]).all() or area < 0:
                    raise ValueError(f"{path}:{line}: invalid cell data")
                # Multi-output cells have a row per output but a shared footprint.
                if name in rows:
                    prev_expr, prev_table, prev_area, prev_delays = rows[name]
                    if area != prev_area:
                        raise ValueError(f"{path}:{line}: inconsistent cell area")
                    expr = prev_expr + "; " + expr
                    table = prev_table + "; " + table
                    delays = prev_delays + delays
                rows[name] = (expr, table, area, delays)
        return cls(Cell(name, *rows[name], i) for i, name in enumerate(sorted(rows), 1))


def load_cell_library(path):
    return CellLibrary.from_csv(path)
