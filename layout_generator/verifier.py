"""Independent x sweep over a segment tree of active y intervals."""

from dataclasses import dataclass

import numpy as np

EPS = 1e-9


@dataclass(frozen=True)
class LegalityReport:
    overlap_pair_count: int
    total_overlap_area: float
    max_overlap_area: float
    out_of_bounds_count: int
    pin_out_of_cell_count: int
    isolated_node_count: int
    actual_density: float
    hpwl: float

    @property
    def is_legal(self):
        return (
            self.overlap_pair_count == self.out_of_bounds_count == self.pin_out_of_cell_count == 0
        )

    def assert_legal(self):
        if not self.is_legal:
            raise AssertionError(f"Illegal layout: {self}")
        return self


def _sweep(lower, upper):
    """O(N log N) for legal layouts, with additional work for reported pairs."""
    n = len(lower)
    events = []
    for i, ((x, _), (r, _)) in enumerate(zip(lower, upper)):
        events.append((float(x), 1, i))
        events.append((float(r), 0, i))  # remove before entering at a shared face
    bottom = lower[:, 1].tolist()
    top = upper[:, 1].tolist()
    right = upper[:, 0].tolist()
    order = sorted(range(n), key=bottom.__getitem__)
    size = 1 << (n - 1).bit_length()
    leaf = [0] * n
    high = [-float("inf")] * (2 * size)
    low = [float("inf")] * (2 * size)
    for k, i in enumerate(order):
        leaf[i] = size + k
        low[size + k] = bottom[i]
    for k in range(size - 1, 0, -1):
        low[k] = low[2 * k]
    count, total, peak = 0, 0.0, 0.0
    for x, enter, i in sorted(events):
        if enter:
            stack = [1]
            while stack:
                k = stack.pop()
                if high[k] <= bottom[i] or low[k] >= top[i]:
                    continue
                if k < size:
                    stack.extend((k * 2, k * 2 + 1))
                    continue
                j = order[k - size]
                area = (min(right[i], right[j]) - x) * (
                    min(top[i], top[j]) - max(bottom[i], bottom[j])
                )
                if area > EPS:
                    count += 1
                    total += area
                    peak = max(peak, area)
        k = leaf[i]
        high[k] = top[i] if enter else -float("inf")
        while k > 1:
            k //= 2
            high[k] = max(high[k * 2], high[k * 2 + 1])
    return count, total, peak


def verify_layout(sample, sizes=None, edge_index=None, edge_attr=None):
    """Accept a LayoutSample, Placement, or raw positions and sizes.

    HPWL sums each symmetric two-pin net once. Isolation is a separate graph metric.
    """
    owner = offsets = None
    if sizes is None:
        positions, sizes = sample.positions, sample.sizes
        edge_index = getattr(sample, "edge_index", None)
        edge_attr = getattr(sample, "edge_attr", None)
        owner = getattr(sample, "pin_owner", None)
        offsets = getattr(sample, "pin_offsets", None)
    else:
        positions = sample
    p, s = np.asarray(positions, float), np.asarray(sizes, float)
    n = len(p)
    if (
        not n
        or p.shape != (n, 2)
        or s.shape != p.shape
        or not np.isfinite(p).all()
        or not np.isfinite(s).all()
        or (s <= 0).any()
    ):
        raise ValueError("Expected finite centers and positive sizes of shape (N,2)")
    lower, upper = p - s / 2, p + s / 2
    count, total, peak = _sweep(lower, upper)
    outside = int(((lower < -1 - EPS) | (upper > 1 + EPS)).any(axis=1).sum())
    bad = 0
    if owner is not None:
        if np.any((owner < 0) | (owner >= n)):
            raise ValueError("Invalid pin owner")
        invalid_pins = (~np.isfinite(offsets) | (abs(offsets) > s[owner] / 2 + EPS)).any(axis=1)
        bad = int(invalid_pins.sum())
    isolated, wire = n, 0.0
    if edge_index is not None:
        edges = np.asarray(edge_index)
        if edges.ndim != 2 or edges.shape[0] != 2 or np.any((edges < 0) | (edges >= n)):
            raise ValueError("Invalid edge index")
        isolated = int(np.count_nonzero(np.bincount(edges.ravel(), minlength=n) == 0))
        attr = np.zeros((edges.shape[1], 4)) if edge_attr is None else np.asarray(edge_attr, float)
        if attr.shape != (edges.shape[1], 4):
            raise ValueError("Invalid pin attributes")
        delta = attr.reshape(-1, 2, 2)
        violations = (~np.isfinite(delta) | (abs(delta) > s[edges.T] / 2 + EPS)).any(axis=2)
        if owner is not None:
            # Count a physical pin once across fanout and both edge directions.
            if violations.any():
                pins = sample.edge_pins
                invalid_pins[np.vstack([pins.T, pins[::-1].T])[violations]] = True
                bad = int(invalid_pins.sum())
        else:
            bad = int((violations.sum() + 1) // 2)
        xy = p[edges.T] + delta
        wire = float(abs(xy[:, 0] - xy[:, 1]).sum() / 2)
    return LegalityReport(
        count, total, peak, outside, bad, isolated, float(s.prod(axis=1).sum() / 4), wire
    )


def assert_legal(sample, *args, **kwargs):
    report = (
        sample if isinstance(sample, LegalityReport) else verify_layout(sample, *args, **kwargs)
    )
    return report.assert_legal()
