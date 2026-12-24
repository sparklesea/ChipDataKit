"""PyTorch hypergraph partitioning on the selected device."""

from typing import NamedTuple

import torch

from .fast_cluster import _CUT_WEIGHT, _MAX_LEVELS, _morton_keys, _right_side, _split_plan


class _Graph(NamedTuple):
    net_ptr: torch.Tensor
    net_nodes: torch.Tensor
    cell_degree: torch.Tensor
    weights: torch.Tensor
    nets: torch.Tensor


def _ids(x):
    return torch.arange(x.numel(), device=x.device)


def _ptr(count):
    return torch.cat((count.new_zeros(1), count.cumsum(0)))


def _sum(index, values, n):
    return values.new_zeros(n).scatter_add_(0, index, values)


def _count(index, n):
    return _sum(index, torch.ones_like(index), n)


def _min(index, values, n, initial):
    return values.new_full((n,), initial).scatter_reduce_(0, index, values, "amin")


def _max(index, values, n, initial=0):
    return values.new_full((n,), initial).scatter_reduce_(0, index, values, "amax")


def _unique(key):
    return torch.unique_consecutive(key.sort().values)


def _merge_nets(nodes, d, w):
    """Group parallel sorted pin sets. Verify hash matches pin by pin."""
    if d.numel() < 2:
        return nodes, d, w
    net = torch.repeat_interleave(d)
    h = (nodes + 1) * 0x517CC1B727220A95
    h = (h ^ (h >> 24)) * 0x27D4EB2F165667C5
    value, ix = _sum(net, h, len(d)).sort(stable=True)
    dup = torch.where((value[1:] == value[:-1]) & (d[ix[1:]] == d[ix[:-1]]))[0]
    left, right = ix[dup], ix[dup + 1]
    size = d[left]
    row = torch.repeat_interleave(size)
    off = _ids(row) - _ptr(size)[row]
    start = _ptr(d)
    diff = nodes[start[left[row]] + off] != nodes[start[right[row]] + off]
    same = _sum(row, diff.long(), len(left)) == 0
    keep = torch.ones_like(d, dtype=torch.bool)
    keep[right[same]] = False
    ids = keep[ix].long().cumsum(0) - 1
    weights = torch.zeros_like(w)
    # Use the first row in each run as the representative.
    weights.scatter_add_(0, ix[keep[ix]][ids], w[ix])
    return nodes[keep[net]], d[keep], weights[keep]


def _compact(nets, nodes, weights, n):
    keys = _unique(nets * n + nodes)
    net, cells = keys // n, keys % n
    degree = _count(net, len(weights))
    keep = degree >= 2
    cells, d, w = _merge_nets(cells[keep[net]], degree[keep], weights[keep])
    return _csr(cells, d, w, n)


def _csr(cells, d, w, n):
    net = torch.repeat_interleave(d, output_size=len(cells))
    return _Graph(_ptr(d), cells, _count(cells, n), w, net)


def _grouped_prefix(ids, values, n):
    """Inclusive sums within contiguous groups."""
    total = _ptr(values)
    first = _min(ids, _ids(ids), n, len(ids))
    return total[1:] - total[first[ids]]


def _admit(target, size, load, cap):
    """Admit a fitting prefix per destination in proposal priority order."""
    order = target.argsort(stable=True)
    dst, sizes = target[order], size[order]
    incoming = _grouped_prefix(dst, sizes, len(load))
    return order[(sizes == 0) | (incoming + load[dst] <= cap)]


def _best(source, score, n):
    # A single winner per node, including exact ties.
    win = torch.where(score == _max(source, score, n, -torch.inf)[source])[0]
    return win[win == _min(source[win], win, n, len(score))[source[win]]]


def _merge(g, area, cap, stop, restrict, rng, rounds):
    """First-choice star contractions. Disjoint centers and leaves per batch."""
    n = len(area)
    parent = _ids(area)
    load = area.clone()
    d = g.net_ptr.diff()
    weight = g.weights.double() / (d - 1)
    degree = g.cell_degree
    net = g.nets
    remaining = n
    hub_scale = area.mean() * 0.25
    for _ in range(rounds):
        # Randomize centers across rounds, favoring low-degree vertices.
        priority = degree.double() + torch.rand(
            n, device=area.device, generator=rng, dtype=area.dtype
        )
        x = parent[g.net_nodes]
        low = _min(net, priority[x], len(d), torch.inf)
        root = _min(net, torch.where(priority[x] == low[net], x, n), len(d), n)
        y = root[net]
        ok = (x != y) & (load[x] + load[y] <= cap)
        if restrict is not None:
            ok &= restrict[x] == restrict[y]
        a, b = x[ok], y[ok]
        scale = torch.where(load > 0, load, hub_scale)
        score = weight[net[ok]] / (scale[a] * scale[b]).pow(0.25)
        src, dst = torch.cat((a, b)), torch.cat((b, a))
        score = torch.cat((score, score))
        # Only mutual first choices can become centers.
        win = _best(src, score, n)
        choice = _ids(area)
        a, b = src[win], dst[win]
        choice[a] = b
        mutual = choice[b] == a
        center = torch.zeros_like(choice, dtype=torch.bool)
        # Favor the hub so multiple leaves can attach in one round.
        votes = _count(b, n)
        center[a] = mutual & (
            (votes[a] > votes[b]) | ((votes[a] == votes[b]) & (priority[a] < priority[b]))
        )
        win = win[center[b]]
        win = win[score[win].argsort(descending=True, stable=True)]
        src, dst = src[win], dst[win]
        take = _admit(dst, load[src], load, cap)[: remaining - stop]
        if not take.numel():
            break
        step = _ids(area)
        step[src[take]] = dst[take]
        parent = step[parent]
        load = _sum(parent, area, n)
        remaining -= len(take)
        if remaining == stop:
            break
    roots = parent == _ids(parent)
    return roots.long().cumsum(0)[parent] - 1, remaining


def _gains(g, labels, k):
    """Reduce pin counts by (net,part), then gains by (cell,target)."""
    n = len(labels)
    cells, net, w = g.net_nodes, g.nets, g.weights
    keys, order = (net * k + labels[cells]).sort()
    unique, inverse, count = torch.unique_consecutive(keys, return_inverse=True, return_counts=True)
    degree = _count(unique // k, len(w))
    length = degree[net] - 1
    source = torch.empty_like(inverse)
    source[order] = inverse
    single = count[source] == 1
    loss = _sum(cells, w[net] * (length == 0), n)
    cost = _sum(cells, w[net] * (~single), n)
    # Expand all distinct target labels except the source itself.
    row = torch.repeat_interleave(length)
    col = _ids(row) + (_ptr(degree)[net] - _ptr(length)[:-1])[row]
    target = unique[col + (col >= source[row]).long()] % k
    key, order = (cells[row] * k + target).sort()
    unique, group = torch.unique_consecutive(key, return_inverse=True)
    cell = unique // k
    row = row[order]
    weight = w[net[row]]
    cut = _sum(group, weight * (single & (length == 1))[row], len(cell)) - loss[cell]
    conn = _sum(group, weight, len(cell)) - cost[cell]
    return cell, unique % k, cut, conn


def _internal_mask(g, part):
    pin = part[g.net_nodes]
    n = len(g.weights)
    return _min(g.nets, pin, n, len(part)) == _max(g.nets, pin, n)


def _objective(g, labels):
    return (g.weights * ~_internal_mask(g, labels)).sum()


def _move(labels, area, load, cap, cell, dst, floor=None):
    """Reserve a source survivor, then enforce the destination budget."""
    src = labels[cell]
    k = len(load)
    positive = area[cell] > 0
    count = _sum(labels, (area > 0).long(), k)
    all_leaving = count == _sum(src, positive.long(), k)
    last = _max(src, torch.where(positive, _ids(src), -1), k, -1)
    ok = ~all_leaving[src] | (last[src] != _ids(src))
    if floor is not None:
        ok &= ~positive | (_prefix(src, area[cell], k) <= load[src] - floor)
    cell, dst = cell[ok], dst[ok]
    take = _admit(dst, area[cell], load, cap)
    labels[cell[take]] = dst[take]
    return len(take)


def _refine(g, labels, area, k, cap, passes, rng, floor=None):
    if not passes or not len(g.weights):
        return labels
    best = labels.clone()
    value = _objective(g, labels)
    for _ in range(passes):
        cell, dst, cut, conn = _gains(g, labels, k)
        load = _sum(labels, area, k)
        score = cut * _CUT_WEIGHT + conn
        valid = (score > 0) & ((area[cell] == 0) | (load[dst] + area[cell] <= cap))
        cell, dst, score = cell[valid], dst[valid], score[valid]
        score = score.double() + 0.2 * torch.rand(
            len(score), device=labels.device, generator=rng, dtype=area.dtype
        )
        win = _best(cell, score, len(area))
        win = win[score[win].argsort(descending=True)]
        if not _move(labels, area, load, cap, cell[win], dst[win], floor):
            break
        new = _objective(g, labels)
        best = torch.where(new <= value, labels, best)
        value = torch.minimum(new, value)
    return best


def _balance(labels, area, k, cap):
    """Pair the smallest excess blocks with free slots on device."""
    for _ in range(8):
        load = _sum(labels, area, k)
        excess = load - cap
        if not (excess > 0).any():
            break
        cell = torch.where((excess[labels] > 0) & (area > 0))[0]
        cell = cell[area[cell].argsort(stable=True)]
        cell = cell[labels[cell].argsort(stable=True)]
        src = labels[cell]
        start = _min(src, _ids(src), k, len(src))
        prefix = _ptr(area[cell])
        leaving = prefix[:-1] - prefix[start[src]]
        spill = cell[(leaving < excess[src]) & (area[cell] < load[src])]
        spill = spill[area[spill].argsort(descending=True)]
        slots = load.argsort()
        sizes = (cap - load[slots]).clamp_min(0)
        # Map the midpoint of each spilling block to ordered free space.
        mid = area[spill].cumsum(0) - area[spill] * 0.5
        target = slots[torch.searchsorted(sizes.cumsum(0), mid).clamp_max(k - 1)]
        fits = area[spill] + load[target] <= cap
        if not _move(labels, area, load, cap, spill[fits], target[fits]):
            break
    return labels


def _pack(area, k, cap, order):
    """Balanced intervals, then largest-first batched packing for tight caps."""
    labels = torch.empty_like(order)
    mid = area[order].cumsum(0) - area[order] * 0.5
    labels[order] = (mid * k / area.sum()).long().clamp_max(k - 1)
    labels = _balance(labels, area, k, cap)
    load = _sum(labels, area, k)
    if (load > 0).all() and (load <= cap).all():
        return labels
    load.zero_()
    for batch in area.argsort(descending=True, stable=True).split(k):
        dst = load.argsort(stable=True)[: len(batch)]
        labels[batch] = dst
        load[dst] += area[batch]
    return _balance(labels, area, k, cap)


def _initial(g, area, k, cap, rng, fast):
    best = value = None
    for i in range(1 if fast else 3):
        groups, n = _merge(g, area, cap * (1 - 0.04 * i), k, None, rng, 10)
        load = _sum(groups, area, n)
        if (load > 0).sum() < k:
            return _pack(area, k, cap, groups.argsort(stable=True))
        rank = load.argsort(descending=True, stable=True)
        ids = torch.empty_like(rank)
        ids[rank[:k]] = _ids(rank[:k])
        if n > k:
            free = (cap - load[rank[:k]]).clamp_min(0)
            extra = load[rank[k:]]
            mid = extra.cumsum(0) - extra * 0.5
            ids[rank[k:]] = torch.searchsorted(free.cumsum(0), mid).clamp_max(k - 1)
        candidate = _balance(ids[groups], area, k, cap)
        cost = _objective(g, candidate)
        if best is None or cost < value:
            best, value = candidate, cost
    return best


def _spatial(pos, area, k, cap):
    xy = pos - pos.amin(0)
    scale = xy.amax(0)
    v = (xy * (65535 / torch.where(scale > 0, scale, 1.0))).long()
    order = _morton_keys(v).argsort(stable=True)
    labels = _pack(area, k, cap, order)
    for _ in range(2):
        load = _sum(labels, area, k)
        centers = torch.stack([_sum(labels, area * x, k) / load for x in pos.T], dim=1)
        dist = (pos - centers[labels]).square().sum(1)
        dst = labels.clone()
        for shift in (-2, -1, 1, 2):
            other = (labels + shift).clamp(0, k - 1)
            d = (pos - centers[other]).square().sum(1)
            dst = torch.where(d < dist, other, dst)
            dist = torch.minimum(dist, d)
        cell = torch.where(labels != dst)[0]
        _move(labels, area, load, cap, cell, dst[cell])
    return labels


def _prefix(index, values, n):
    order = index.argsort(stable=True)
    result = torch.empty_like(values)
    result[order] = _grouped_prefix(index[order], values[order], n)
    return result


def _internal(g, part):
    inside = _internal_mask(g, part)
    return _csr(g.net_nodes[inside[g.nets]], g.net_ptr.diff()[inside], g.weights[inside], len(part))


def _seed_sides(order, part, area, mass, slots):
    """Area quantiles of locally ordered blocks for every parent in one scan."""
    parents = len(slots) // 2
    order = order[part[order].argsort(stable=True)]
    p = part[order]
    size = area[order]
    start = _ptr(_count(p, parents))
    prefix = _ptr(size)
    total = prefix[start].diff()
    left, right = slots[::2], slots[1::2]
    target = total * left / (left + right)
    mid = prefix[1:] - prefix[start[p]] - size * 0.5
    ordered_mass = mass[order]
    count = _ptr(ordered_mass)
    before = count[:-1] - count[start[p]]
    blocks = count[start].diff()
    side = torch.empty_like(part)
    side[order] = _right_side(p, mid, target, before, blocks, ordered_mass, left, right).long()
    return side


def _two_way(g, part, side, area, mass, slots, budget, floor, passes):
    """Exact two-way FM gains on the flat batch. No pin-by-target expansion."""
    cells, nets, weights = g.net_nodes, g.nets, g.weights
    degree = g.net_ptr.diff()
    for _ in range(passes):
        src = 2 * part + side
        load = _sum(src, area, len(slots))
        ones = _sum(nets, side[cells], len(weights))
        same = torch.where(side[cells].bool(), ones[nets], (degree - ones)[nets])
        # Cutting an internal net costs one, removing its last pin saves one.
        gain = _sum(
            cells, weights[nets] * ((same == 1).long() - (same == degree[nets]).long()), len(area)
        )
        excess = load - budget
        repair = (excess[src] > 0) & (area > 0)
        move = torch.where(
            ((gain > 0) | repair)
            & (slots[src ^ 1] > 0)
            & ((area == 0) | (area <= -excess[src ^ 1]))
        )[0]
        if not move.numel():
            break
        move = move[gain[move].argsort(descending=True, stable=True)]
        a = src[move]
        size = area[move]
        sent = _prefix(a, size, len(slots))
        counts = _sum(src, mass, len(slots))
        remaining = counts[a] - _prefix(a, mass[move], len(slots))
        take = (size == 0) | (
            (sent <= -excess[a ^ 1])
            & (sent <= load[a] - floor[a])
            & (remaining >= torch.minimum(slots[a], counts[a]))
            & ((gain[move] > 0) | (sent - size < excess[a]))
        )
        side[move] ^= take.long()
    return side


class TensorPartitioner:
    def __init__(
        self, ptr, pins, movable, area, k, cap, limit, seed, device, *, macro_aware: bool = True
    ):
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(int(seed))
        self.k, self.cap = k, cap
        self.n_std = len(area)
        if not 1 <= k <= self.n_std:
            raise ValueError("Invalid number of standard-cell clusters")
        self.area = torch.as_tensor(area, device=device, dtype=torch.float64)
        self.movable = torch.as_tensor(movable.copy(), device=device)
        self.degree = torch.as_tensor(ptr.copy(), device=device).diff()
        self.net = torch.repeat_interleave(self.degree, output_size=len(pins))
        self.pins = torch.as_tensor(pins.copy(), device=device)
        valid = self.degree[self.net] <= limit
        cells = self.movable.long().cumsum(0) - 1
        if macro_aware and len(movable) > self.n_std:
            cells = torch.where(self.movable, cells, self.n_std + _ids(cells) - cells - 1)
            self.area = torch.nn.functional.pad(self.area, (0, len(movable) - self.n_std))
        else:
            valid &= self.movable[self.pins]
        self.graph = _compact(
            self.net[valid],
            cells[self.pins[valid]],
            torch.ones_like(self.degree),
            len(self.area),
        )

    def _cycle(self, labels, passes, fast, floor=None):
        g, area, k, cap = self.graph, self.area, self.k, self.cap
        levels = []
        mean = area.sum() / k
        while len(area) > 3 * k and len(g.weights) and len(levels) < _MAX_LEVELS:
            bound = torch.minimum(mean * 0.65, area.mean() * (4.5 if fast else 3))
            parent, n = _merge(g, area, bound, 3 * k, labels, self.rng, 3 if fast else 2)
            if n > 0.95 * len(area):
                break
            levels.append((g, area, parent))
            area = _sum(parent, area, n)
            g = _compact(g.nets, parent[g.net_nodes], g.weights, n)
            if labels is not None:
                labels = _min(parent, labels, n, k)
        if labels is None:
            labels = _initial(g, area, k, cap, self.rng, fast)
        while True:
            labels = _balance(labels, area, k, cap)
            labels = _refine(g, labels, area, k, cap, passes, self.rng, floor)
            if not levels:
                break
            g, area, parent = levels.pop()
            labels = labels[parent]
        load = _sum(labels, area, k)
        if ((load <= 0) | (load > cap)).any():
            labels = _pack(area, k, cap, labels.argsort(stable=True))
        return labels

    def _recursive(self, passes, vcycles, high):
        k, cap, area = self.k, self.cap, self.area
        mean = area.sum() / k
        part = torch.zeros_like(area, dtype=torch.long)
        rounds = min(passes, 3 if high or vcycles == 2 else 2)
        for plan in _split_plan(k):
            slots = torch.as_tensor(plan, device=self.device)
            parents = len(slots) // 2
            g = self.graph if parents == 1 else _internal(self.graph, part)
            p, size = part, area
            mass = (area > 0).long()
            levels = []
            while len(size) > 40 * parents and len(g.weights) and len(levels) < _MAX_LEVELS:
                bound = torch.minimum(mean * (k // parents) / 16, size.mean() * 5)
                parent, n = _merge(g, size, bound, 32 * parents, None, self.rng, 3)
                if n > 0.95 * len(size):
                    break
                levels.append((g, size, mass, p, parent))
                mass = _sum(parent, mass, n)
                size = _sum(parent, size, n)
                g = _compact(g.nets, parent[g.net_nodes], g.weights, n)
                p = _min(parent, p, n, k)
            order = _ids(size)
            if len(g.weights):
                bound = mean * max(1, k // (2 * parents))
                groups, n = _merge(g, size, bound, parents, None, self.rng, 6)
                rank = _sum(groups, size, n).argsort(descending=True, stable=True)
                order = rank.argsort()[groups].argsort(stable=True)
            side = _seed_sides(order, p, size, mass, slots)
            floor = mean * slots.double() * 0.85
            budget = torch.minimum(
                cap * slots.double(), mean * (slots + 0.08 * slots.double().sqrt())
            )
            while True:
                side = _two_way(g, p, side, size, mass, slots, budget, floor, rounds)
                if not levels:
                    break
                g, size, mass, p, parent = levels.pop()
                side = side[parent]
            child = 2 * part + side
            # Repair straddling coarse blocks on the affected siblings only.
            load = _sum(child, area, len(slots))
            bad = ((load > budget) | (load < floor)).view(-1, 2).any(dim=1)
            idx = torch.where(bad[part])[0]
            if idx.numel():
                order = side[idx].argsort(stable=True)
                side[idx] = _seed_sides(order, part[idx], area[idx], mass[idx], slots)
                child = 2 * part + side
            part = ((slots > 0).long().cumsum(0) - 1)[child]

        part = _balance(part, area, k, cap)
        load = _sum(part, area, k)
        if ((load < 0.6 * mean) | (load > cap)).any():
            part = _pack(area, k, cap, part.argsort(stable=True))
        if not passes:
            return part
        return self._cycle(part, min(passes, vcycles), False, 0.6 * mean)

    def partition(self, algorithm, pos, passes, fast, vcycles, *, high=False):
        k, area = self.k, self.area
        if k == 1 or k == self.n_std:
            labels = _ids(area) % k
        elif algorithm == "spatial_topo":
            labels = _spatial(
                torch.as_tensor(pos, device=self.device), area[: self.n_std], k, self.cap
            )
            if len(area) > self.n_std:
                labels = torch.nn.functional.pad(labels, (0, len(area) - self.n_std))
            labels = _refine(self.graph, labels, area, k, self.cap, passes, self.rng)
        elif not len(self.graph.weights):
            labels = _pack(area, k, self.cap, _ids(area))
        elif not fast and k > 2:
            labels = self._recursive(passes, vcycles, high)
        else:
            labels = self._cycle(None, passes, fast)
            if vcycles == 2 and passes:
                labels = self._cycle(labels, passes, fast)
        self.labels = labels[: self.n_std]
        return self.labels.cpu().numpy()

    def fold(self):
        mapping = (~self.movable).long().cumsum(0) + self.k - 1
        mapping[self.movable] = self.labels
        n = len(mapping)
        mapped = mapping[self.pins]
        keys = _unique(self.net * n + mapped)
        net, nodes = keys // n, keys % n
        d = _count(net, len(self.degree))
        cuts = d >= 2
        counts = torch.stack(
            (
                (self.degree >= 2).sum(),
                cuts.sum(),
                (d - 1).clamp_min(0).sum(),
                (_count(self.net[mapped < self.k], len(d)) >= 2).sum(),
                (_count(net[nodes < self.k], len(d)) >= 2).sum(),
            )
        )
        nodes, d, _ = _merge_nets(nodes[cuts[net]], d[cuts], torch.ones_like(d[cuts]))
        ptr = _ptr(d)
        hub = nodes[ptr[:-1]][torch.repeat_interleave(d)]
        spoke = nodes != hub
        pairs = _unique(hub[spoke] * n + nodes[spoke])
        a, b = pairs // n, pairs % n
        edges = torch.stack((torch.cat((a, b)), torch.cat((b, a))))
        total, cut, conn, std_total, std_cut = counts.tolist()
        metrics = dict(
            hyperedge_cut=cut,
            total_multi_pin_nets=total,
            cut_ratio=cut / total if total else 0.0,
            connectivity_lambda_minus_1=conn,
            std_cell_hyperedge_cut=std_cut,
            std_cell_multi_pin_nets=std_total,
            std_cell_cut_ratio=std_cut / std_total if std_total else 0.0,
        )
        return ptr.cpu().numpy(), nodes.cpu().numpy(), edges.cpu().numpy(), metrics
