"""Local physical edits with persistent cell identities and pin-level net updates."""

from dataclasses import dataclass, replace

import numpy as np

from .config import EVENTS, EcoConfig
from .model import LayoutSample, Placement
from .netlist import assemble, connect, first_pins, pin_offsets, pins
from .placer import SpatialGrid, _grid_capacity, geometry, pitch
from .verifier import LegalityReport, assert_legal


@dataclass
class EcoEvent:
    event_type: str
    pre: LayoutSample
    post: LayoutSample
    old_to_new_idx: np.ndarray
    changed_mask: np.ndarray  # post indices, including surviving endpoints of edited nets
    pre_report: LegalityReport
    post_report: LegalityReport

    @property
    def pre_hpwl(self):
        return self.pre_report.hpwl

    @property
    def post_hpwl(self):
        return self.post_report.hpwl


class LocalLegalizer:
    """Try nearby site gaps, then push the proposal along obstructing faces."""

    def __init__(self, sample):
        self.step = pitch(sample.config)
        self.min_aspect = (
            0 if sample.config.placement_mode == "shelf" else sample.config.min_realized_aspect
        )
        self.cap = _grid_capacity(self.step).astype(int)
        self.span = np.rint(sample.sizes.astype(float) / self.step).astype(int)
        self.lo = np.rint((sample.positions.astype(float) + 1) / self.step - self.span / 2).astype(
            int
        )
        self.grid = SpatialGrid(sample.num_nodes, self.cap)
        for j, (l, r) in enumerate(zip(self.lo, self.lo + self.span)):
            self.grid.insert(j, (*l, *r))

    def edit(self, i, add, rng):
        def candidate(spot, size):
            if spot is None:
                return None
            pos, stored = geometry(np.array(spot), size, self.step)
            if self.min_aspect and stored.min() < self.min_aspect * float(stored.max()):
                return None
            return pos, stored

        original = self.span[i]
        origin = self.lo[i]
        if add:
            for factor in (0.65, 0.35, 0.15, 0.06):
                size = np.maximum(1, np.rint(original * factor).astype(int))
                for p in (origin, *rng.integers(0, self.cap, size=(6, 2))):
                    spot = self.grid.project(p, size, self.cap, budget=24)
                    if (result := candidate(spot, size)) is not None:
                        return result
            size = np.ones(2, int)
            for pos, span in zip(self.lo, self.span):
                for p in (pos + span - [0, 1], pos + span - [1, 0], pos - [1, 0], pos - [0, 1]):
                    spot = self.grid.project(p, size, self.cap, budget=2)
                    if (result := candidate(spot, size)) is not None:
                        return result
        else:
            for sign in (1, -1):
                for axis in rng.permutation(2):
                    size = original.copy()
                    size[axis] += sign * max(1, round(0.15 * size[axis]))
                    if size[axis] <= 0:
                        continue
                    spot = self.grid.project(origin, size, self.cap, (i,))
                    if (result := candidate(spot, size)) is not None:
                        return result
        raise ValueError("No free legal site for this edit")


def _rewire(pairs, owner, source, n, rng):
    """Move a sink, preserving driver polarity and avoiding duplicate nets."""
    out, inp = first_pins(owner, source, n)
    used = set(map(tuple, pairs.T))
    for e in rng.permutation(pairs.shape[1]):
        a, b = pairs[:, e]
        for v in (rng.integers(n) + np.arange(n)) % n:
            if v not in (owner[a], owner[b]) and (a, inp[v]) not in used:
                pairs[1, e] = inp[v]
                return [owner[a], owner[b], v]
        if (out[owner[b]], inp[owner[a]]) not in used:
            pairs[:, e] = out[owner[b]], inp[owner[a]]
            return [owner[a], owner[b]]
    raise ValueError("No alternative pin connection")


def apply_eco(sample, event_type, seed=17):
    """Replace preserves logical identity and regenerates terminal locations."""
    if event_type not in EVENTS:
        raise ValueError(event_type)
    rng = np.random.default_rng(seed)
    before = assert_legal(sample)
    n = sample.num_nodes
    add, delete = event_type == "add", event_type == "delete"
    if delete and n <= 2:
        raise ValueError("Deletion would leave fewer than two cells")
    choices = np.flatnonzero(~sample.is_macro)
    i = rng.choice(choices) if len(choices) else rng.integers(n)
    keep = np.ones(n, bool)
    if delete:
        keep[i] = False
    mapping = np.where(keep, keep.cumsum() - 1, -1)
    cfg = replace(sample.config, num_nodes=n + add - delete)
    changed = np.zeros(cfg.num_nodes, bool)
    pos, size = sample.positions[keep], sample.sizes[keep]
    macro, ports = sample.is_macro[keep], sample.is_ports[keep]
    live = keep[sample.pin_owner]
    owner = mapping[sample.pin_owner[live]]
    offsets = sample.pin_offsets[live]
    source = sample.pin_is_source[live]
    pairs = sample.edge_pins

    if delete:
        incident = (~live[pairs]).any(axis=0)
        touched = mapping[sample.pin_owner[pairs[:, incident]]]
        changed[touched[touched >= 0]] = True
        pairs = (live.cumsum() - 1)[pairs[:, ~incident]]
    elif add or event_type in ("resize", "replace"):
        legalizer = LocalLegalizer(sample)
        if not add and np.all(legalizer.span[i] == 1):
            larger = np.flatnonzero((legalizer.span > 1).any(axis=1))
            if len(larger):
                i = rng.choice(larger)
        p, s = legalizer.edit(i, add, rng)
        if add:
            pos, size = np.vstack([pos, p]), np.vstack([size, s])
            macro, ports = np.append(macro, False), np.append(ports, False)
            ids, off, role = pins(
                size[-1:], cfg, rng, mean_area=size.astype(float).prod(axis=1).mean()
            )
            owner = np.concatenate([owner, ids + n])
            offsets = np.vstack([offsets, off])
            source = np.concatenate([source, role])
            changed[n] = True
        else:
            mask = owner == i
            if event_type == "replace":
                offsets[mask] = pin_offsets(np.broadcast_to(s, (mask.sum(), 2)), cfg, rng)
            else:
                offsets[mask] = offsets[mask].astype(float) / size[i] * s
            pos[i], size[i] = p, s
            changed[i] = True
    else:
        pairs = pairs.copy()
        changed[_rewire(pairs, owner, source, n, rng)] = True

    # Repair only cells whose last net was removed, plus the newly added cell.
    preserved = pairs.shape[1]
    pairs = connect(pos, owner, source, pairs, 0, rng)
    changed[owner[pairs[:, preserved:]]] = True
    post = assemble(Placement(pos, size, macro, ports), cfg, owner, offsets, source, pairs)
    return EcoEvent(event_type, sample, post, mapping, changed, before, assert_legal(post))


def generate_eco_sequence(sample, config=None):
    """Cycle in the requested order. Independent edits always use the original sample."""
    config = config or EcoConfig()
    base = sample
    events = []
    for k in range(config.num_events):
        event = apply_eco(base, config.event_types[k % len(config.event_types)], config.seed + k)
        events.append(event)
        if config.sequential:
            base = event.post
    return events
