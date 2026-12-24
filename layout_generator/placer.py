"""Area-weighted guillotine packing on integer site coordinates."""

import math
from bisect import bisect_left
from itertools import product

import numpy as np

from .config import LayoutGenConfig
from .model import Placement


def pitch(config):
    # Half a native tick is still exactly representable throughout the die.
    return np.array([config.site_width or 2**-22, config.row_height or 2**-22])


def _grid_capacity(step):
    return np.floor(2 / step + 1e-10)


def _round_inward(limit):
    sizes = limit.astype(np.float32)
    inward = sizes > limit
    sizes[inward] = np.nextafter(sizes[inward], np.float32(0))
    if np.any(sizes <= 0):
        raise ValueError("Pitch below float32 resolution")
    return sizes


def geometry(lo, span, step):
    """Convert site boxes to float32, rounding shared faces inward if necessary."""
    size = span * step
    center = lo * step - 1 + size / 2
    pos = center.astype(np.float32)
    return pos, _round_inward(size - 2 * abs(center - pos))


def bounds(pos, size):
    half = size.astype(float) * 0.5
    return (*(pos - half), *(pos + half))


class SpatialGrid:
    """Sparse AABB buckets, including rectangles spanning multiple buckets."""

    def __init__(self, n, extent=(2, 2)):
        self.scale = tuple(math.sqrt(n) / a for a in extent) * 2
        self.buckets = {}
        self.boxes = {}

    def keys(self, box):
        x, y, r, t = (math.floor((v + 1) * scale) for v, scale in zip(box, self.scale))
        return product(range(x, r + 1), range(y, t + 1))

    def insert(self, i, box):
        self.boxes[i] = box
        for k in self.keys(box):
            self.buckets.setdefault(k, []).append(i)

    def conflicts(self, box, ignore=()):
        left, bottom, right, top = box
        found = set()
        for k in self.keys(box):
            for i in self.buckets.get(k, ()):
                if i in ignore or i in found:
                    continue
                x, y, u, v = self.boxes[i]
                if x < right and left < u and y < top and bottom < v:
                    found.add(i)
        return sorted(found)

    def project(self, origin, span, capacity, ignore=(), budget=64):
        """Push a proposed site box to blocking faces in increasing L1 displacement."""
        import heapq

        pending, seen = [], set()
        w, h = span

        def offer(x, y):
            x = max(0, min(x, capacity[0] - w))
            y = max(0, min(y, capacity[1] - h))
            if (x, y) not in seen:
                heapq.heappush(pending, (abs(x - origin[0]) + abs(y - origin[1]), x, y))
                seen.add((x, y))

        if np.any(span > capacity):
            return None
        offer(*origin)
        while pending and budget:
            _, x, y = heapq.heappop(pending)
            budget -= 1
            hits = self.conflicts((x, y, x + w, y + h), ignore)
            if not hits:
                return x, y
            for i in hits[:4]:
                left, bottom, right, top = self.boxes[i]
                offer(left - w, y)
                offer(right, y)
                offer(x, bottom - h)
                offer(x, top)
        return None


def _draw(rng, mode, low, high, n):
    if mode == "uniform":
        return rng.uniform(low, high, n)
    if mode == "log_uniform":
        return np.exp(rng.uniform(np.log(low), np.log(high), n))
    return np.clip(rng.exponential(math.sqrt(low * high), n), low, high)


def _allocate(total, weights):
    """Cumulative rounding with one guaranteed tick per segment."""
    if total < len(weights):
        raise ValueError("Grid too coarse for requested packing")
    cuts = np.cumsum(weights, dtype=float)
    return 1 + np.diff(
        np.rint(cuts * ((total - len(weights)) / cuts[-1])).astype(np.int64), prepend=0
    )


def _groups(ids, widths, count, capacity):
    # Split near equal aggregate width, leaving enough sites for later shelves.
    cum = widths[ids].cumsum()
    ends = np.searchsorted(cum, cum[-1] * np.arange(1, count) / count) + 1
    start = 0
    for i, end in enumerate(ends):
        left = count - i - 1
        stop = min(
            start + capacity, len(ids) - left, max(start + 1, len(ids) - left * capacity, end)
        )
        yield ids[start:stop]
        start = stop
    yield ids[start:]


def _shelf(config, rng, macro, area, aspect, step, cols, rows):
    """Group cells by height and pack macro shelves from opposite edges."""
    n = config.num_nodes
    width = np.sqrt(area * aspect)
    height = area / width
    shelves = []
    groups = []
    for flag in (True, False):
        ids = np.flatnonzero(macro == flag)
        if not len(ids):
            continue
        gx, gy = np.ceil(config.macro_clearance / step).astype(int) if flag else (0, 0)
        cap = int(cols // (1 + gx))
        if cap < 1:
            raise ValueError("Grid or macro clearance infeasible")
        ids = ids[
            np.argsort(
                height[ids]
                * rng.uniform(1 - 0.12 * config.jitter, 1 + 0.12 * config.jitter, len(ids))
            )
        ]
        groups.append((ids, gx, gy, cap, math.ceil(len(ids) / cap)))
    spare = rows - sum(g[-1] * (1 + g[2]) for g in groups)
    if spare < 0:
        raise ValueError("Grid too coarse for cells and macro clearance")
    for ids, gx, gy, cap, minimum in groups:
        count = min(
            len(ids), minimum + spare // (1 + gy), max(minimum, round(width[ids].sum() / 2))
        )
        spare -= (count - minimum) * (1 + gy)
        blocks = list(_groups(ids, width, count, cap))
        rng.shuffle(blocks)
        for block in blocks:
            rng.shuffle(block)
            shelves.append((block, gx, gy))
    weights = [area[ids].sum() for ids, _, _ in shelves]
    heights = _allocate(rows - sum(g[2] for g in shelves), weights)
    # Relax vertical then horizontal clearance to reach the target density.
    desired = 4 * config.target_density / step.prod()
    for axis in ("y", "x", None):
        available = sum(
            float(h) * (cols - len(ids) * gx) for h, (ids, gx, _) in zip(heights, shelves)
        )
        if available >= desired or axis is None:
            break
        if axis == "y":
            shelves = [(ids, gx, 0) for ids, gx, _ in shelves]
            heights = _allocate(rows, weights)
        else:
            shelves = [(ids, 0, gy) for ids, _, gy in shelves]
    fill = min(1.0, 4 * config.target_density / (available * step.prod()))
    lo = np.empty((n, 2), np.int64)
    span = np.empty_like(lo)
    y = 0
    residual = 0.0
    top = rows
    for index, ((ids, gx, gy), h) in enumerate(zip(shelves, heights)):
        k = len(ids)
        usable = cols - k * gx
        # Share whitespace between axes and carry quantization error across rows.
        core_h = min(h, max(1, math.ceil(h * fill), round(h * fill ** rng.uniform(0.15, 0.65))))
        target = float(usable) * h * fill + residual
        used = min(usable, max(k, round(target / core_h)))
        widths = _allocate(used, area[ids])
        # Rebalance heights within the shelf without changing its area budget.
        cell_h = np.full(k, core_h)
        if not config.row_height and k > 1:
            perturb = rng.uniform(-1, 1, k)
            perturb -= np.average(perturb, weights=widths)
            cell_h += np.rint(0.5 * config.jitter * min(h - core_h, core_h - 1) * perturb).astype(
                int
            )
        residual = target - float(widths @ cell_h)
        gaps = (1 - config.jitter) + config.jitter * rng.exponential(size=k + 1)
        dx = np.rint((usable - used) * np.cumsum(gaps)[:-1] / gaps.sum()).astype(int)
        dy = 0.5 + config.jitter * (rng.random(k) - 0.5)
        lo[ids, 0] = np.cumsum(widths) - widths + dx + gx * np.arange(k)
        if macro[ids[0]] and index % 2:
            top -= h + gy
            base = top + gy
        else:
            base = y
            y += h + gy
        lo[ids, 1] = base + np.rint((h - cell_h) * dy).astype(int)
        span[ids, 0] = widths
        span[ids, 1] = cell_h
    if rng.integers(2):
        lo[:, 1] = rows - lo[:, 1] - span[:, 1]
    return lo, span


def _partition(ids, box, area, step, config, rng, lo, slots):
    """Tile a site rectangle. Each child must have at least one site per node."""
    weights = area.tolist()
    sx, sy = step.tolist()
    constrained = config.min_realized_aspect > 0
    jitter = config.jitter

    def split(nodes, x, y, w, h):
        n = len(nodes)
        if n == 1:
            lo[nodes[0]] = x, y
            slots[nodes[0]] = w, h
            return

        # Group similar weights locally to avoid extreme final cuts.
        if n <= (16 if constrained else 8):
            nodes.sort(key=weights.__getitem__, reverse=rng.random() < 0.5)
        total = sum(weights[i] for i in nodes)
        # Balanced cuts protect the smaller child's aspect ratio.
        goal = total * (0.5 if constrained else 0.5 + jitter * (rng.random() - 0.5) * 0.32)
        left = weights[nodes[0]]
        k = 1
        while k < n - 1 and left + weights[nodes[k]] / 2 < goal:
            left += weights[nodes[k]]
            k += 1

        vertical = w > 1 and (
            h == 1 or w * sx > h * sy * (1 if constrained else 1 + jitter * (rng.random() - 0.5))
        )
        length, cross = (w, h) if vertical else (h, w)
        minimum = math.ceil(k / cross)
        maximum = length - math.ceil((n - k) / cross)
        if minimum > maximum:
            # A nearly full grid requires a whole column/row of nodes on one side.
            k = max(1, k // cross) * cross
            cut = k // cross
        else:
            cut = min(maximum, max(minimum, round(length * left / total)))
        if vertical:
            split(nodes[:k], x, y, cut, h)
            split(nodes[k:], x + cut, y, w - cut, h)
        else:
            split(nodes[:k], x, y, w, cut)
            split(nodes[k:], x, y + cut, w, h - cut)

    split(rng.permutation(ids).tolist(), *box)


def _bands(length, weights, minimum):
    """Divide an axis into two edge bands and a core, reserving site capacity."""
    if sum(minimum) > length:
        raise ValueError("Grid too coarse for perimeter and core")
    sizes = []
    for i, weight in enumerate(weights):
        available = length - sum(minimum[i + 1 :])
        ideal = round(length * weight / sum(weights[i:])) if weight else 0
        size = min(available, max(minimum[i], ideal))
        sizes.append(size)
        length -= size
    return sizes


def _perimeter_bands(macro, area, cols, rows):
    """Carve full-width bottom/top strips, then left/right stacks between them."""
    cells = np.flatnonzero(~macro)
    groups = [[], [], [], []]
    loads = [0.0] * 4
    # Balance area, limiting the number of macros on short edges of coarse grids.
    macros = np.flatnonzero(macro)
    side_height = max(1, int(rows * (1 - area[macros].sum() / (2 * area.sum()))))
    limits = [cols, cols, side_height, side_height]
    for i in macros[np.argsort(-area[macros])]:
        side = min(range(4), key=lambda j: (len(groups[j]) >= limits[j], loads[j]))
        groups[side].append(i)
        loads[side] += area[i]

    def min_widths(height):
        return [math.ceil(n / height) for n in (len(groups[2]), len(groups[3]), len(cells))]

    # The middle must fit both vertical stacks and all standard cells.
    middle = 0
    if groups[2] or groups[3] or len(cells):
        middle = bisect_left(range(1, rows + 1), True, key=lambda h: sum(min_widths(h)) <= cols) + 1
    core_area = area[cells].sum()
    bottom, top, h = _bands(
        rows,
        [loads[0], loads[1], loads[2] + loads[3] + core_area],
        [math.ceil(len(groups[0]) / cols), math.ceil(len(groups[1]) / cols), middle],
    )
    left, right, w = _bands(cols, [loads[2], loads[3], core_area], min_widths(h or 1))
    boxes = [
        (0, 0, cols, bottom),
        (0, rows - top, cols, top),
        (0, bottom, left, h),
        (cols - right, bottom, right, h),
    ]
    return groups, boxes, cells, (left, bottom, w, h)


def _usable_slots(slots, step, min_aspect):
    """Cap each physical side by the opposite side divided by the aspect floor."""
    if not min_aspect:
        return slots
    limit = (slots * step)[:, ::-1] / (step * min_aspect)
    return np.minimum(slots, np.floor(limit)).astype(np.int64)


def _perimeter(config, rng, macro, area, step, cols, rows, lo, slots, offset):
    groups, boxes, cells, core = _perimeter_bands(macro, area, cols, rows)
    gap = np.ceil(config.macro_clearance / step).astype(int)
    inset = np.zeros_like(slots)
    for side, (ids, box) in enumerate(zip(groups, boxes)):
        if not ids:
            continue
        axis = 1 if side < 2 else 0
        along = 1 - axis
        length = box[2 + along]
        offset[ids, axis] = side % 2
        # Use multiple ranks if one rank would force undersized macro widths.
        thickness = box[2 + axis] * step[axis]
        min_sites = max(1, math.ceil(thickness * config.min_realized_aspect / step[along]))
        if len(ids) * min_sites > length:
            _partition(ids, box, area, step, config, rng, lo, slots)
            continue
        rng.shuffle(ids)
        count = len(ids) - 1
        spacing = min(gap[along], (length - len(ids)) // max(1, count))
        inset[ids[:-1], along] = spacing
        inset[ids, axis] = min(gap[axis], box[2 + axis] - 1)
        lengths = _allocate(length - count * spacing, area[ids]) + inset[ids, along]
        lo[ids] = box[:2]
        slots[ids] = box[2:]
        lo[ids, along] += lengths.cumsum() - lengths
        slots[ids, along] = lengths

    if len(cells):
        left, bottom, w, h = core
        if config.row_height and len(cells) >= h and not config.min_realized_aspect:
            rng.shuffle(cells)
            for y, row in enumerate(_groups(cells, area, h, w)):
                widths = _allocate(w, area[row])
                lo[row, 0] = left + widths.cumsum() - widths
                lo[row, 1] = bottom + y
                slots[row, 0] = widths
                slots[row, 1] = 1
        else:
            _partition(cells, core, area, step, config, rng, lo, slots)

    # Halve snapped gaps until the target density fits.
    desired = 4 * config.target_density / step.prod()
    while inset.any():
        usable = _usable_slots(slots - inset, step, config.min_realized_aspect)
        if usable.prod(axis=1).sum() >= desired and usable.min() > 0:
            break
        inset //= 2
    lo += (offset == 1) * inset
    slots -= inset


def _fit_slots(config, rng, macro, area, aspect, step, cols, rows):
    lo = np.empty((len(area), 2), dtype=np.int64)
    slots = np.empty_like(lo)
    offset = 0.5 + config.jitter * (rng.random(lo.shape) - 0.5)
    min_aspect = config.min_realized_aspect
    # Group sites when a single site violates the aspect floor.
    unit = np.maximum(1, np.ceil(min_aspect * step[::-1] / step)).astype(int)
    grid = step * unit
    cols, rows = cols // int(unit[0]), rows // int(unit[1])
    if cols * rows < len(area):
        raise ValueError("Grid too coarse for minimum aspect")
    if config.placement_mode == "perimeter_macro" and macro.any():
        _perimeter(config, rng, macro, area, grid, cols, rows, lo, slots, offset)
    else:
        _partition(np.arange(len(area)), (0, 0, cols, rows), area, grid, config, rng, lo, slots)
    lo *= unit
    slots *= unit

    # Use trimmed capacity for fill and full slots for jitter and edge anchors.
    usable = _usable_slots(slots, step, min_aspect)
    capacity = usable.prod(axis=1)
    desired = 4 * config.target_density / step.prod()
    minimum = unit.prod()
    free = capacity - minimum
    fill = np.clip((desired - minimum * len(area)) / max(1, free.sum()), 0, 1)
    targets = minimum + free * fill
    fraction = targets / capacity
    # Round the coarser dimension first to limit area error.
    pitch_ratio = float(step[1] / step[0])
    ratio = aspect * step[1] / step[0]
    bias = np.log(ratio * usable[:, 1] / usable[:, 0]) * 0.15
    share = np.clip(0.5 + bias + config.jitter * rng.uniform(-0.18, 0.18, len(area)), 0.1, 0.9)
    span = np.empty_like(slots)
    residual = 0.0
    # Small slots last give the carried area error the finest resolution.
    for i in np.argsort(-capacity):
        w, h = usable[i]
        target = targets[i] + residual
        if w <= h:
            width = min(w, max(1, math.ceil(target / h), round(w * fraction[i] ** (1 - share[i]))))
            if min_aspect:
                # width² >= area * min_aspect in physical units.
                lower = math.sqrt(max(0, target) * min_aspect * pitch_ratio)
                width = min(w, max(width, math.ceil(lower)))
            height = min(h, max(1, round(target / width)))
        else:
            height = min(h, max(1, math.ceil(target / w), round(h * fraction[i] ** share[i])))
            if min_aspect:
                lower = math.sqrt(max(0, target) * min_aspect / pitch_ratio)
                height = min(h, max(height, math.ceil(lower)))
            width = min(w, max(1, round(target / height)))
        if min_aspect:
            width = max(unit[0], min(width, math.floor(height * pitch_ratio / min_aspect)))
            height = max(unit[1], min(height, math.floor(width / pitch_ratio / min_aspect)))
        span[i] = width, height
        residual = target - width * height
    lo += np.rint(offset * (slots - span)).astype(int)
    return lo, span


def place(config: LayoutGenConfig, rng=None) -> Placement:
    """Pack integer site boxes and validate the stored float32 geometry."""
    rng = np.random.default_rng(config.seed) if rng is None else rng
    n = config.num_nodes
    step = pitch(config)
    cols, rows = map(int, _grid_capacity(step))
    macro = np.arange(n) < round(config.macro_ratio * n)
    if config.size_mode == "long_side_sq":
        scale = config.size_scale or math.sqrt(config.min_size * config.max_size)
        length = np.clip(rng.exponential(scale, n), config.min_size, config.max_size)
        aspect = rng.uniform(config.min_aspect, config.max_aspect, n)
        area = length * (length * aspect)
    else:
        area = _draw(rng, config.size_distribution, config.min_size, config.max_size, n)
        aspect = _draw(rng, config.aspect_distribution, config.min_aspect, config.max_aspect, n)
    area[macro] *= config.macro_area_scale
    area *= 4 / area.sum()
    if cols * rows < n:
        raise ValueError("Grid too coarse for requested packing")
    pack = _shelf if config.placement_mode == "shelf" else _fit_slots
    lo, span = pack(config, rng, macro, area, aspect, step, cols, rows)
    pos, sizes = geometry(lo, span, step)
    if config.min_realized_aspect and pack is _fit_slots:
        # Inward float32 rounding can lower the realized aspect ratio.
        limit = sizes[:, ::-1].astype(float) / config.min_realized_aspect
        sizes = _round_inward(np.minimum(sizes, limit))
    grid = SpatialGrid(n)
    for i, (p, s) in enumerate(zip(pos, sizes)):
        box = bounds(p, s)
        if grid.conflicts(box):
            raise ArithmeticError("Overlapping packed cells")
        grid.insert(i, box)
    return Placement(pos, sizes, macro, np.zeros(n, bool))
