"""Synthetic legal placements and sparse pin graphs."""

import numpy as np

from .config import EcoConfig, LayoutGenConfig
from .dynamic_eco import EcoEvent, apply_eco, generate_eco_sequence
from .model import LayoutSample, Placement
from .netlist import generate_netlist
from .placer import place
from .verifier import LegalityReport, assert_legal, verify_layout


def generate_layout(config=None):
    config = config or LayoutGenConfig()
    rng = np.random.default_rng(config.seed)
    sample = generate_netlist(place(config, rng), config, rng)
    assert_legal(sample)
    return sample


__all__ = [
    "EcoConfig",
    "EcoEvent",
    "LayoutGenConfig",
    "LayoutSample",
    "LegalityReport",
    "Placement",
    "apply_eco",
    "assert_legal",
    "generate_eco_sequence",
    "generate_layout",
    "generate_netlist",
    "place",
    "verify_layout",
]
