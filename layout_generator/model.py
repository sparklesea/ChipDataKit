"""The first half of edge columns contains physical two-pin nets."""

from dataclasses import dataclass

import numpy as np

from .config import LayoutGenConfig


@dataclass
class Placement:
    positions: np.ndarray
    sizes: np.ndarray
    is_macro: np.ndarray
    is_ports: np.ndarray

    @property
    def actual_density(self):
        return float(np.prod(self.sizes.astype(float), axis=1).sum() / 4)


@dataclass
class LayoutSample(Placement):
    config: LayoutGenConfig
    pin_owner: np.ndarray
    pin_offsets: np.ndarray
    pin_is_source: np.ndarray
    edge_pins: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray

    @property
    def num_nodes(self):
        return len(self.positions)

    @property
    def num_nets(self):
        return self.edge_index.shape[1] // 2
