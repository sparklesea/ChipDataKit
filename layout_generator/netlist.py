"""Sparse two-terminal nets with flat, role-specific pin indices."""

import numpy as np

from .model import LayoutSample


def pin_offsets(sizes, cfg, rng):
    m = len(sizes)
    offsets = rng.uniform(-1, 1, (m, 2))
    boundary = np.flatnonzero(rng.random(m) >= cfg.interior_pin_ratio)
    axis = rng.integers(2, size=len(boundary))
    offsets[boundary, axis] = rng.choice([-1, 1], len(boundary))
    return (offsets * sizes * 0.5).astype(np.float32)


def pins(sizes, cfg, rng, mean_area=None):
    area = sizes.astype(float).prod(axis=1)
    if cfg.pins_mode == "rent_binomial":
        trials = np.clip(np.ceil(cfg.rent_k * area**cfg.rent_p), 4, 2 * cfg.max_pins)
        count = np.clip(rng.binomial(trials.astype(int), 0.5), 2, cfg.max_pins)
    else:
        count = np.clip(
            np.rint(cfg.rent_k * (area / (mean_area or area.mean())) ** cfg.rent_p),
            2,
            cfg.max_pins,
        ).astype(int)
    owner = np.repeat(np.arange(len(count)), count)
    m = len(owner)
    offsets = pin_offsets(sizes[owner], cfg, rng)
    source = rng.random(m) < 0.5
    starts = count.cumsum() - count
    source[starts] = True
    source[starts + 1] = False
    return owner, offsets, source


def _neighbors(xy, source, radius, *, rng=None, probability=1.0):
    """Join source buckets with adjacent sink buckets, bounding temporary storage."""
    side = min(10**8, max(1, int(2 / radius)))
    buckets = np.minimum(side - 1, np.maximum(0, ((xy + 1) * (side / 2)).astype(np.int64)))
    stride = side + 2
    key = buckets[:, 0] * stride + buckets[:, 1]
    sinks = np.flatnonzero(~source)
    sinks = sinks[np.argsort(key[sinks])]
    ks = key[sinks]
    src = np.flatnonzero(source)
    shifts = np.array([i * stride + j for i in (-1, 0, 1) for j in (-1, 0, 1)])
    for begin in range(0, len(src), 4096):
        batch = src[begin : begin + 4096]
        wanted = (key[batch, None] + shifts).ravel()
        a = np.searchsorted(ks, wanted)
        lengths = np.searchsorted(ks, wanted, "right") - a
        end = lengths.cumsum()
        base = a - (end - lengths)
        for start in range(0, int(end[-1]), 131072):
            stop = min(start + 131072, end[-1])
            if probability < 1:
                # Binomial sampling avoids materializing all candidate pairs.
                count = rng.binomial(stop - start, probability)
                indices = start + rng.choice(stop - start, count, replace=False, shuffle=False)
                indices.sort()
            else:
                indices = np.arange(start, stop)
            slot = np.searchsorted(end, indices, side="right")
            yield batch[slot // 9], sinks[base[slot] + indices]


def _local_edges(xy, owner, source, cfg, rng):
    scale = cfg.decay_scale or 1.25 / np.sqrt(cfg.num_nodes)
    probability = cfg.edge_probability
    proposal = 1.0
    if cfg.decay_scale_range is not None:
        low, high = cfg.decay_scale_range
        scale = np.exp(rng.uniform(np.log(low), np.log(high)))
        # Clustered pins on a bounded die give subquadratic neighbor growth.
        proposal = min(1.0, probability * (low / scale) ** 1.55)
        probability = 1.0
    radius = cfg.cutoff_radius or 3 * scale
    for a, b in _neighbors(xy, source, radius, rng=rng, probability=proposal):
        delta = xy[a] - xy[b]
        if cfg.distance_metric.lower() == "l1":
            d = np.abs(delta).sum(axis=1)
        else:
            d = np.hypot(delta[:, 0], delta[:, 1])
        valid = (owner[a] != owner[b]) & (d <= radius)
        norm = d[valid] / scale
        prob = np.exp(-norm) if cfg.edge_decay == "exponential" else np.maximum(0, 1 - norm)
        chosen = np.flatnonzero(valid)[rng.random(len(norm)) < probability * prob]
        if len(chosen):
            yield np.stack([a[chosen], b[chosen]])


def first_pins(owner, source, n):
    p = np.full((2, n), len(owner), int)
    np.minimum.at(p, ((~source).astype(int), owner), np.arange(len(owner)))
    return p


def connect(positions, owner, source, local, ratio, rng):
    n = len(positions)
    linked = np.bincount(owner[local.ravel()], minlength=n) > 0
    if linked.all() and not ratio:
        return local
    out, inp = first_pins(owner, source, n)
    # Adjacent cells in alternating scan rows are close even at row boundaries.
    row = np.floor((positions[:, 1] + 1) * np.sqrt(n) / 2).astype(int)
    order = np.lexsort((positions[:, 0] * np.where(row % 2, 1, -1), row))
    repair = []
    for j, i in enumerate(order):
        if not linked[i]:
            k = order[j + 1 if j + 1 < n else j - 1]
            repair.append((out[i], inp[k]))
            linked[i] = linked[k] = True
    if repair:
        local = np.concatenate([local, np.array(repair).T], axis=1)
    extra = round(local.shape[1] * ratio / (1 - ratio))
    if not extra:
        return local
    # Endpoints in opposite outer thirds of the wider axis.
    spans = np.ptp(positions, axis=0)
    axis = spans.argmax()
    x = positions[:, axis]
    extent = spans[axis]
    left = np.flatnonzero(x <= x.min() + extent / 3)
    right = np.flatnonzero(x >= x.max() - extent / 3)
    # Sample from the Cartesian product without constructing a dense matrix.
    available = len(left) * len(right)
    draw = rng.choice(2 * available, min(extra, 2 * available), replace=False)
    flip = draw >= available
    a, b = left[(draw % available) // len(right)], right[draw % len(right)]
    long = np.stack([out[np.where(flip, b, a)], inp[np.where(flip, a, b)]])
    return np.concatenate([local, long], axis=1)


def assemble(placement, cfg, owner, offsets, source, pairs):
    """Keep one copy of each physical pin pair and mirror endpoint order."""
    indices = np.unique(pairs.T, axis=0, return_index=True)[1]
    # Preserve physical net order across ECO edits.
    pairs = pairs[:, np.sort(indices)]
    directed = np.concatenate([pairs, pairs[::-1]], axis=1)
    return LayoutSample(
        placement.positions,
        placement.sizes,
        placement.is_macro,
        placement.is_ports,
        cfg,
        owner,
        offsets,
        source,
        pairs,
        owner[directed].astype(np.int64),
        offsets[directed.T].reshape(-1, 4),
    )


def generate_netlist(placement, cfg, rng=None):
    rng = np.random.default_rng(cfg.seed) if rng is None else rng
    owner, offsets, source = pins(placement.sizes, cfg, rng)
    xy = placement.positions[owner].astype(float) + offsets
    edges = list(_local_edges(xy, owner, source, cfg, rng))
    local = np.concatenate(edges, axis=1) if edges else np.empty((2, 0), int)
    pairs = connect(placement.positions, owner, source, local, cfg.long_range_ratio, rng)
    return assemble(placement, cfg, owner, offsets, source, pairs)
