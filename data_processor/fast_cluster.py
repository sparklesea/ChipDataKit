"""Sparse multilevel hypergraph partitioning with input-order node IDs."""

import csv
import json
from dataclasses import dataclass, fields
from itertools import chain, pairwise
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np


class BookshelfHypergraph(NamedTuple):
    node_areas: np.ndarray
    net_ptr: np.ndarray
    net_nodes: np.ndarray
    is_fixed_or_macro: np.ndarray
    positions: np.ndarray


@dataclass
class ClusterResult:
    """labels covers movable standard cells only, in input order.

    node_to_clustered_id includes preserved nodes, numbered after the K
    clusters. Coarse nets are unique undirected pin sets, with a symmetric
    star projection in coarse_edge_index. Metrics count original nets.
    """

    labels: np.ndarray
    node_to_clustered_id: np.ndarray
    cluster_areas: np.ndarray
    cluster_sizes: np.ndarray
    cluster_cell_counts: np.ndarray
    cluster_positions: np.ndarray | None
    coarse_net_ptr: np.ndarray
    coarse_net_nodes: np.ndarray
    coarse_edge_index: np.ndarray
    metrics: dict


def _rows(path):
    with path.open("rb", buffering=1024 * 256) as stream:
        for line in stream:
            row = line.partition(b"#")[0].split()
            if row and row[0] != b"UCLA":
                yield row


def _count(row, name):
    if row[0].rstrip(b":") != name:
        raise ValueError(f"Expected {name.decode()} header")
    return int(row[-1])


def read_bookshelf_hypergraph(aux_path, macro_height_factor=2.0):
    """Read Bookshelf in DBUs, converting lower-left coordinates to centers.

    Set macro_height_factor to None or zero to use only explicit fixed tags.
    """
    aux = Path(aux_path)
    files = {}
    for line in aux.read_text().splitlines():
        for name in line.partition("#")[0].partition(":")[2].split():
            files[Path(name).suffix.lower()] = aux.parent / name
    if not {".nodes", ".nets", ".pl"} <= files.keys():
        raise ValueError("Expected .nodes, .nets and .pl in Bookshelf aux")
    rows = _rows(files[".nodes"])
    n = _count(next(rows), b"NumNodes")
    _count(next(rows), b"NumTerminals")
    sizes = np.empty((n, 2))
    fixed = np.zeros(n, bool)
    ids = {}
    for i, row in enumerate(rows):
        if i >= n or row[0] in ids:
            raise ValueError("Duplicate node or incorrect NumNodes")
        ids[row[0]] = i
        sizes[i, 0], sizes[i, 1] = float(row[1]), float(row[2])
        fixed[i] = len(row) > 3 and row[3].lower().startswith(b"terminal")
    if len(ids) != n or (sizes < 0).any():
        raise ValueError("Incorrect node count or negative dimensions")
    pos = np.full((n, 2), np.nan)
    for row in _rows(files[".pl"]):
        i = ids[row[0]]
        pos[i, 0], pos[i, 1] = float(row[1]), float(row[2])
        if row[-1].upper().startswith(b"/FIXED"):
            fixed[i] = True
    if not np.isfinite(pos).all():
        raise ValueError("Missing or invalid placement")
    pos += sizes * 0.5
    if macro_height_factor and not fixed.all():
        fixed |= sizes[:, 1] > macro_height_factor * np.median(sizes[~fixed, 1])

    with files[".nets"].open("rb", buffering=1024 * 256) as stream:
        headers = (line.partition(b"#")[0].split() for line in stream)
        rows = (r for r in headers if r and r[0] != b"UCLA")
        m = _count(next(rows), b"NumNets")
        p = _count(next(rows), b"NumPins")
        ptr = np.zeros(m + 1, np.int64)
        pins = np.empty(p, np.int32)
        net = pin = end = 0
        for line in stream:
            parts = line.split(None, 1)
            if not parts or parts[0].startswith(b"#"):
                continue
            if parts[0].rstrip(b":") == b"NetDegree":
                if pin != end or net >= m:
                    raise ValueError("Incorrect NetDegree or NumNets")
                end += int(parts[1].lstrip(b" :\t").split(None, 1)[0])
                net += 1
                ptr[net] = end
            else:
                if pin >= end or pin >= p:
                    raise ValueError("Incorrect pin count")
                pins[pin] = ids[parts[0]]
                pin += 1
        if net != m or pin != p or pin != end:
            raise ValueError("Incomplete Bookshelf netlist")
    return BookshelfHypergraph(sizes.prod(axis=1), ptr, pins, fixed, pos)


def _starts(sorted_keys):
    return np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])


def _unique_keys(keys):
    ordered = np.sort(keys, kind="stable")
    return ordered[np.r_[True, ordered[1:] != ordered[:-1]]] if keys.size else ordered


def _ptr(counts):
    return np.r_[0, np.cumsum(counts, dtype=np.int64)]


@dataclass
class _Incidence:
    net_ptr: np.ndarray
    net_nodes: np.ndarray
    cell_degree: np.ndarray
    weights: np.ndarray
    nets: np.ndarray


def _compact(nets, nodes, weights, n):
    """Canonicalize contracted nets, preserving multiplicity in weights."""
    nets, nodes = np.divmod(_unique_keys(nets * n + nodes), n)
    degree = np.bincount(nets, minlength=len(weights))
    keep = degree >= 2
    nodes = nodes[keep[nets]]
    degree, weights = degree[keep], weights[keep]
    if degree.size:
        # A fingerprint only selects candidates. Compare pins before merging.
        offsets = _ptr(degree)[:-1]
        hashed = (nodes + 1) * 0x517CC1B727220A95
        hashed ^= hashed >> 24
        fingerprint = np.add.reduceat(hashed * 0x27D4EB2F165667C5, offsets)
        ix = np.argsort(fingerprint, kind="stable")
        dup = np.flatnonzero(np.diff(fingerprint[ix]) == 0)
        if dup.size:
            left, right = ix[dup], ix[dup + 1]
            same = degree[left] == degree[right]
            left, right = left[same], right[same]
            if left.size:
                lengths = degree[left]
                row = np.repeat(np.arange(len(left)), lengths)
                starts = _ptr(lengths)[:-1]
                pos = np.arange(len(row)) - starts[row]
                equal = nodes[offsets[left[row]] + pos] == nodes[offsets[right[row]] + pos]
                same = np.logical_and.reduceat(equal, starts)
                keep = np.ones(len(degree), bool)
                keep[right[same]] = False
                ids = np.cumsum(keep[ix]) - 1
                merged = np.bincount(ids, weights=weights[ix])
                weights[ix[keep[ix]]] = merged
                nodes = nodes[np.repeat(keep, degree)]
                degree, weights = degree[keep], weights[keep]
    return _csr(nodes, degree, weights, n)


def _csr(nodes, degree, weights, n):
    nets = np.repeat(np.arange(len(degree)), degree)
    return _Incidence(
        _ptr(degree),
        nodes,
        np.bincount(nodes, minlength=n),
        weights,
        nets,
    )


def _incidence(ptr, pins, movable, limit, macro_aware=True):
    degree = np.diff(ptr)
    ids = np.cumsum(movable) - 1
    nets = np.repeat(np.arange(len(degree)), degree)
    valid = degree[nets] <= limit
    n = int(movable.sum())
    if macro_aware and n < len(movable):
        ids[~movable] = n + np.arange(len(movable) - n)
        n = len(movable)
    else:
        valid &= movable[pins]
    return _compact(nets[valid], ids[pins[valid]], np.ones(len(degree)), n)


def _links(g, area, cap, rng, restrict, first_choice):
    """Score full small nets and use a first-choice star on larger nets."""
    n = len(area)
    d = np.diff(g.net_ptr)
    w = g.weights / (d - 1)
    cells = g.net_nodes
    # Prefer low-degree centers so global hubs do not dominate local merges.
    priority = g.cell_degree + rng.random(n)
    center = np.minimum.reduceat(priority[cells], g.net_ptr[:-1])
    roots = np.minimum.reduceat(
        np.where(priority[cells] == center[g.nets], cells, n), g.net_ptr[:-1]
    )
    a, b, net = roots[g.nets], cells, g.nets
    valid = (a != b) & (area[a] + area[b] <= cap)
    if restrict is not None:
        valid &= restrict[a] == restrict[b]
    a, b, net = a[valid], b[valid], net[valid]
    if not first_choice and len(net):
        # Include non-center pairs for short nets.
        short = d[net] <= 6
        x, e = b[short], net[short]
        aa, bb, ee = [a], [b], [net]
        for j in range(1, 5):
            ok = (e[:-j] == e[j:]) & (area[x[:-j]] + area[x[j:]] <= cap)
            aa.append(x[:-j][ok])
            bb.append(x[j:][ok])
            ee.append(e[:-j][ok])
        a, b, net = map(np.concatenate, (aa, bb, ee))
    if not a.size:
        return a, b
    # A hub has zero physical load but a finite matching score.
    scale = np.where(area > 0, area, area.mean() * 0.25)
    if first_choice:
        scores = w[net] / (scale[a] * scale[b]) ** 0.25
        top = np.zeros(n)
        np.maximum.at(top, a, scores)
        np.maximum.at(top, b, scores)
        keep = (scores >= top[a]) | (scores >= top[b])
        rank = np.argsort(-scores[keep].view(np.int64), kind="stable")
        return a[keep][rank], b[keep][rank]
    key = np.minimum(a, b) * n + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    keys = key[order]
    start = _starts(keys)
    scores = np.add.reduceat(w[net[order]], start)
    a, b = np.divmod(keys[start], n)
    scores /= (scale[a] * scale[b]) ** 0.25
    # Limit weak merges so the remaining blocks still fit.
    rank = np.argsort(-scores.view(np.int64), kind="stable")[: 3 * n]
    return a[rank], b[rank]


def _contract(area, a, b, cap, k):
    """Greedy first-choice merges with union by size and path halving."""
    n = len(area)
    parent = list(range(n))
    size = [1] * n
    load = area.tolist()
    remaining = n
    for x, y in zip(a.tolist(), b.tolist()):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        while parent[y] != y:
            parent[y] = parent[parent[y]]
            y = parent[y]
        if x == y or load[x] + load[y] > cap:
            continue
        if size[x] < size[y]:
            x, y = y, x
        parent[y] = x
        size[x] += size[y]
        load[x] += load[y]
        remaining -= 1
        if remaining == k:
            break
    for i, x in enumerate(parent):
        while parent[x] != x:
            x = parent[x]
        parent[i] = x
    roots = np.asarray(parent)
    return (np.cumsum(roots == np.arange(n)) - 1)[roots]


def _distribute(ordered_area, k):
    """Rank midpoints against equal-area boundaries, breaking ties to the right."""
    prefix = np.cumsum(ordered_area)
    boundaries = np.arange(1, k, dtype=float) * (prefix[-1] / k)
    mid = prefix - ordered_area * 0.5
    merged = np.concatenate((boundaries, mid))
    ranks = np.argsort(merged.view(np.int64), kind="stable")
    return np.flatnonzero(ranks >= k - 1) - np.arange(len(mid))


def _loads(labels, area, k):
    """Avoid sequential summation drift for cells with fractional areas."""
    load = np.bincount(labels, weights=area, minlength=k)
    if load.sum() != area.sum():
        order = np.argsort(labels, kind="stable")
        starts = _starts(labels[order])
        load[labels[order[starts]]] = np.add.reduceat(area[order], starts)
    return load


def _grouped_prefix(values, starts):
    """Inclusive sums within contiguous groups."""
    prefix = np.r_[0.0, np.cumsum(values)]
    lengths = np.diff(np.r_[starts, len(values)])
    return prefix[1:] - np.repeat(prefix[starts], lengths)


def _pack(order, area, k, cap):
    """Spatial initialization or fine-level fallback for tight capacities."""
    labels = np.empty(len(area), np.int64)
    labels[order] = _distribute(area[order], k)
    load = _loads(labels, area, k)
    if load.min() > 0 and load.max() <= cap:
        return labels

    # Preserve locality by moving only overflow cells.
    rank = order[np.argsort(-area[order].view(np.int64), kind="stable")]
    by_bin = rank[np.argsort(labels[rank], kind="stable")]
    starts = _starts(labels[by_bin])
    within = _grouped_prefix(area[by_bin], starts)
    spill = np.zeros(len(area), bool)
    spill[by_bin] = within > cap
    spill[by_bin[starts]] = False
    load = np.bincount(labels[~spill], weights=area[~spill], minlength=k)
    _fill(labels, rank[spill[rank]], area, load.tolist(), cap)
    load = _loads(labels, area, k)
    if load.min() > 0 and load.max() <= cap:
        return labels

    # If local repair fails, repack all cells largest first.
    labels[rank[:k]] = np.arange(k)
    _fill(labels, rank[k:], area, area[rank[:k]].tolist(), cap)
    return labels


def _tight_pack(area, k, cap):
    """Last resort for indivisible cells after the multilevel repairs fail."""
    order = np.argsort(-area, kind="stable")
    labels = _pack(order, area, k, cap)
    load = _loads(labels, area, k)
    if load.min() > 0 and load.max() <= cap:
        return labels

    # Bound the bin-packing search and treat equal-load bins as interchangeable.
    if len(order) > 256:
        return None
    load.fill(0)
    remaining = 100_000
    visited = set()

    def place(i):
        nonlocal remaining
        if i == len(order):
            return True
        state = (i, np.sort(load).tobytes())
        if state in visited:
            return False
        visited.add(state)
        remaining -= 1
        cell = order[i]
        size = area[cell]
        seen = set()
        for dst in np.argsort(-load):
            if remaining <= 0:
                break
            old = load[dst]
            if old in seen or old + size > cap:
                continue
            seen.add(old)
            labels[cell] = dst
            load[dst] = old + size
            if place(i + 1):
                return True
            load[dst] = old
        return False

    if not place(0):
        return None
    # A feasible solution using fewer bins can always be split further.
    count = np.bincount(labels, minlength=k)
    for dst in np.flatnonzero(count == 0):
        cell = np.flatnonzero(count[labels] > 1)[0]
        count[labels[cell]] -= 1
        labels[cell] = dst
        count[dst] = 1
    return labels


def _fill(labels, cells, area, load, cap, repair=False):
    """Use a fixed-width bucket queue for constant-time least-loaded placement."""
    buckets = [[] for _ in range(4096)]
    occupied = 0
    scale = (len(buckets) - 1) / cap

    def enqueue(i):
        nonlocal occupied
        bucket = min(int(load[i] * scale), len(buckets) - 1)
        buckets[bucket].append(i)
        occupied |= 1 << bucket

    for i in range(len(load)):
        if not repair or load[i] < cap:
            enqueue(i)
    for cell in cells.tolist():
        size = float(area[cell])
        if repair:
            source = labels[cell]
            if load[source] <= cap or load[source] <= size:
                continue
            if not occupied:
                break
        index = (occupied & -occupied).bit_length() - 1
        i = buckets[index].pop()
        if not buckets[index]:
            occupied ^= 1 << index
        if repair:
            if load[i] + size > cap:
                # Candidates are ascending. Defer splits to the next level.
                break
            load[source] -= size
            if load[source] < cap:
                enqueue(source)
        load[i] += size
        labels[cell] = i
        enqueue(i)


def _morton(pos):
    """Interleave the bits of two normalized 16-bit coordinates."""
    xy = pos - pos.min(axis=0)
    scale = xy.max(axis=0)
    v = (xy * (65535 / np.where(scale > 0, scale, 1))).astype(np.uint32)
    return np.argsort(_morton_keys(v), kind="stable")


def _morton_keys(v):
    for shift, mask in (
        (8, 0x00FF00FF),
        (4, 0x0F0F0F0F),
        (2, 0x33333333),
        (1, 0x55555555),
    ):
        v = (v | (v << shift)) & mask
    return v[:, 0] | (v[:, 1] << 1)


def _centers(labels, area, pos, load):
    return np.column_stack([np.bincount(labels, weights=area * x) / load for x in pos.T])


def _move(labels, cells, targets, area, k, cap, floor=0):
    """Reserve one cell per source and admit only fitting inbound prefixes."""
    load = np.bincount(labels, weights=area, minlength=k)
    positive = area[cells] > 0
    src = labels[cells]
    count = np.bincount(labels[area > 0], minlength=k)
    leaving = np.bincount(src[positive], minlength=k)
    last = np.full(k, -1)
    np.maximum.at(last, src[positive], cells[positive])
    keep = (cells != last[src]) | (leaving[src] < count[src])
    if floor:
        keep &= ~positive | (_prefix(src, area[cells], k) <= load[src] - floor)
    keep &= ~positive | (area[cells] + load[targets] <= cap)
    order = np.argsort(targets[keep], kind="stable")
    dst = targets[keep][order]
    cells = cells[keep][order]
    if not cells.size:
        return 0
    incoming = _grouped_prefix(area[cells], _starts(dst))
    fits = (area[cells] == 0) | (incoming + load[dst] <= cap)
    labels[cells[fits]] = dst[fits]
    return fits.sum()


def _spatial_update(labels, area, pos, k, cap):
    # Adjacent Morton intervals give a constant-size candidate set per cell.
    for _ in range(2):
        centers = _centers(labels, area, pos, np.bincount(labels, weights=area))
        distance = ((pos - centers[labels]) ** 2).sum(axis=1)
        target = labels.copy()
        for shift in (-2, -1, 1, 2):
            neighbor = np.clip(labels + shift, 0, k - 1)
            d = ((pos - centers[neighbor]) ** 2).sum(axis=1)
            better = d < distance
            target[better] = neighbor[better]
            distance[better] = d[better]
        cells = np.flatnonzero(target != labels)
        if not _move(labels, cells, target[cells], area, k, cap):
            break


# Prioritize uncut nets, using connectivity to guide moves on high fanout nets.
_CUT_WEIGHT = 25
_MAX_LEVELS = 24


def _gains(g, labels, k, prune=False):
    """Exact (cut, lambda-1) savings for every adjacent destination.

    For each incident net, charge the target-independent cost once per node.
    Credit each distinct adjacent part once, irrespective of its pin count.
    """
    cells, nets, w = g.net_nodes, g.nets, g.weights
    pin = labels[cells]
    inside = _internal_mask(g, pin)
    loss = np.bincount(cells, weights=(inside * w)[nets], minlength=len(labels))
    idx = np.flatnonzero(~inside[nets])
    if not idx.size:
        return (idx,) * 4
    bn, bc = nets[idx], cells[idx]
    keys = bn * k + pin[idx]
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = _starts(sorted_keys)
    e, t = np.divmod(sorted_keys[starts], k)
    counts = np.diff(np.r_[starts, len(bn)])
    single = np.empty(len(bn), bool)
    single[order] = np.repeat(counts == 1, counts)
    degree = np.bincount(e, minlength=len(w))
    cost = loss + np.bincount(bc[~single], weights=w[bn[~single]], minlength=len(labels))
    # Expand distinct boundary labels only. Skip the source slot.
    if prune:
        # Even hitting every adjacent label cannot pay this node's losses.
        possible = w[bn] * (1 + _CUT_WEIGHT * (single & (degree[bn] == 2)))
        upper = np.bincount(bc, weights=possible, minlength=len(labels))
        use = (upper > cost + _CUT_WEIGHT * loss)[bc]
        if not use.any():
            return (idx[:0],) * 4
    size = degree[bn] - 1

    first = _ptr(degree)[bn]
    src = np.empty_like(bn)
    src[order] = np.repeat(np.arange(len(e)), counts)
    if prune:
        bn, bc, single, size, first, src = (x[use] for x in (bn, bc, single, size, first, src))
    offset = _ptr(size)[:-1]
    row = np.repeat(np.arange(len(bn)), size)
    col = np.arange(len(row)) + (first - offset)[row]
    dst = t[col + (col >= src[row])]
    key = bc[row] * k + dst
    if len(labels) * k < 2**32:
        key = key.astype(np.uint32)
    rank = np.argsort(key, kind="stable")
    ordered = key[rank]
    starts = _starts(ordered)
    cell, target = np.divmod(ordered[starts].astype(np.int64), k)
    rows = row[rank]
    weight = w[bn[rows]]
    cut = np.add.reduceat(weight * (single & (degree[bn] == 2))[rows], starts) - loss[cell]
    conn = np.add.reduceat(weight, starts) - cost[cell]
    return cell, target, cut, conn


def _objective(g, labels):
    if not g.weights.size:
        return 0
    return g.weights[~_internal_mask(g, labels[g.net_nodes])].sum()


def _refine(g, labels, area, k, cap, passes, rng, floor=0):
    if not passes or not g.weights.size:
        return labels
    best = labels.copy()
    value = _objective(g, labels)
    for _ in range(passes):
        cell, target, cut, conn = _gains(g, labels, k, True)
        score = cut * _CUT_WEIGHT + conn
        load = np.bincount(labels, weights=area, minlength=k)
        ok = (score > 0) & ((area[cell] == 0) | (load[target] + area[cell] <= cap))
        cell, target, score = cell[ok], target[ok], score[ok]
        if not cell.size:
            break
        score += rng.random(len(cell)) * 0.2
        top = np.zeros(len(area))
        np.maximum.at(top, cell, score)
        winners = np.flatnonzero(score == top[cell])
        # A floating-point tie must never schedule the same vertex twice.
        winners = winners[_starts(cell[winners])]
        winners = winners[np.argsort(-score[winners].view(np.int64), kind="stable")]
        if not _move(labels, cell[winners], target[winners], area, k, cap, floor):
            break
        new = _objective(g, labels)
        if new <= value:
            best, value = labels.copy(), new
    return best


def _initial(g, area, k, cap, rng, fast):
    # Limit restarts when coarsening stalls.
    best = None
    for i in range(1 if fast or len(area) > 5 * k else 2):
        bound = cap * (1 - 0.04 * i)
        a, b = _links(g, area, bound, rng, None, False)
        groups = _contract(area, a, b, float(bound), k)
        load = np.bincount(groups, weights=area)
        if np.count_nonzero(load) < k:
            return _pack(np.argsort(groups, kind="stable"), area, k, cap)
        rank = np.argsort(-load.view(np.int64), kind="stable")
        ids = np.empty_like(rank)
        ids[rank] = np.arange(len(load))
        if len(load) > k:
            _fill(ids, rank[k:], load, load[rank[:k]].tolist(), cap)
        labels = ids[groups]
        overload = np.maximum(np.bincount(labels, weights=area) - cap, 0).sum()
        cost = (overload, _objective(g, labels))
        if best is None or cost < best[0]:
            best = cost, labels
    return best[1]


def _balance(labels, area, k, cap):
    """Repair overflows using whole blocks where possible, deferring splits."""
    load = np.bincount(labels, weights=area, minlength=k)
    if load.max() <= cap:
        return
    cells = np.flatnonzero((load[labels] > cap) & (area > 0))
    order = cells[np.argsort(area[cells].view(np.int64), kind="stable")]
    _fill(labels, order, area, load.tolist(), cap, repair=True)


def _partition(graph, area, k, cap, passes, rng, fast, labels=None, floor=0):
    levels = []
    mean = area.sum() / k
    while len(area) > 3 * k and graph.weights.size and len(levels) < _MAX_LEVELS:
        bound = min(mean * 0.65, area.mean() * (4.5 if fast else 3))
        a, b = _links(graph, area, bound, rng, labels, True)
        parent = _contract(area, a, b, float(bound), 3 * k)
        n = int(parent.max()) + 1
        if n > 0.95 * len(area):
            break
        levels.append((graph, area, parent))
        area = np.bincount(parent, weights=area)
        graph = _compact(graph.nets, parent[graph.net_nodes], graph.weights, n)
        if labels is not None:
            coarse = np.empty(n, np.int64)
            coarse[parent] = labels
            labels = coarse
    if labels is None:
        labels = _initial(graph, area, k, cap, rng, fast)
    while True:
        _balance(labels, area, k, cap)
        labels = _refine(graph, labels, area, k, cap, passes, rng, floor)
        if not levels:
            break
        graph, area, parent = levels.pop()
        labels = labels[parent]
    load = _loads(labels, area, k)
    if load.min() <= 0 or load.max() > cap:
        return _pack(np.argsort(labels, kind="stable"), area, k, cap)
    return labels


def _macro_affinity(ptr, nodes, k, preserved):
    """Folded pin sets preserve adjacency even on nets above the degree limit."""
    if not preserved:
        return 0.0
    mixed = (nodes[ptr[:-1]] < k) & (nodes[ptr[1:] - 1] >= k)
    # Sorted nets put all cluster IDs before all preserved IDs. Bit sets
    # avoid expanding large global nets into macro-by-cluster pairs.
    seen = [0] * preserved
    for start, end in zip(ptr[:-1][mixed].tolist(), ptr[1:][mixed].tolist()):
        mask = 0
        for node in nodes[start:end].tolist():
            if node < k:
                mask |= 1 << node
            else:
                seen[node - k] |= mask
    return sum(map(int.bit_count, seen)) / preserved


def _split_plan(k):
    """Flat child slot counts. An already finished part has children (1, 0)."""
    slots = np.array([k])
    while slots.max() > 1:
        left = np.maximum(1, slots // 2)
        children = np.column_stack((left, slots - left)).ravel()
        yield children
        slots = children[children > 0]


def _prefix(index, values, n):
    """Inclusive segmented sums in proposal order, restored to input order."""
    order = np.argsort(index, kind="stable")
    ids = index[order]
    prefix = _ptr(np.bincount(ids, minlength=n))
    total = np.r_[0.0, np.cumsum(values[order])]
    result = np.empty_like(values)
    result[order] = total[1:] - total[prefix[ids]]
    return result


def _internal_mask(g, pin):
    starts = g.net_ptr[:-1]
    return np.minimum.reduceat(pin, starts) == np.maximum.reduceat(pin, starts)


def _internal(g, part):
    inside = _internal_mask(g, part[g.net_nodes])
    return _csr(
        g.net_nodes[inside[g.nets]], np.diff(g.net_ptr)[inside], g.weights[inside], len(part)
    )


def _right_side(p, mid, target, before, blocks, mass, left, right):
    """Reserve positive blocks for both children and their descendant leaves."""
    return (
        (right[p] > 0)
        & (before > 0)
        & (((mid >= target[p]) & (before >= left[p])) | (blocks[p] - before - mass < right[p]))
    )


def _seed_sides(order, part, area, mass, slots):
    """Split a locality-preserving order at each parent's area quantile."""
    parents = len(slots) // 2
    order = order[np.argsort(part[order], kind="stable")]
    p = part[order]
    size = area[order]
    start = _ptr(np.bincount(p, minlength=parents))
    prefix = np.r_[0.0, np.cumsum(size)]
    total = np.diff(prefix[start])
    left, right = slots[::2], slots[1::2]
    target = total * left / (left + right)
    mid = prefix[1:] - prefix[start[p]] - size * 0.5
    ordered_mass = mass[order]
    count = _ptr(ordered_mass)
    before = count[:-1] - count[start[p]]
    blocks = np.diff(count[start])
    side = np.empty_like(part)
    side[order] = _right_side(p, mid, target, before, blocks, ordered_mass, left, right)
    return side


def _two_way(g, part, side, area, mass, slots, budget, floor, passes):
    """Parallel FM on internal nets. For two sides, cut and lambda-1 coincide."""
    cells, nets, weights = g.net_nodes, g.nets, g.weights
    degree = np.diff(g.net_ptr)
    for _ in range(passes):
        src = 2 * part + side
        load = np.bincount(src, weights=area, minlength=len(slots))
        # A singleton pin on its side saves a cut. An internal net costs one.
        ones = np.bincount(nets, weights=side[cells], minlength=len(weights))
        same = np.where(side[cells], ones[nets], (degree - ones)[nets])
        gain = np.bincount(
            cells,
            weights=weights[nets] * ((same == 1).astype(int) - (same == degree[nets])),
            minlength=len(area),
        )
        excess = load - budget
        repair = (excess[src] > 0) & (area > 0)
        move = np.flatnonzero(
            ((gain > 0) | repair)
            & (slots[src ^ 1] > 0)
            & ((area == 0) | (area <= -excess[src ^ 1]))
        )
        if not move.size:
            break
        move = move[np.argsort(-gain[move], kind="stable")]
        a = src[move]
        size = area[move]
        sent = _prefix(a, size, len(slots))
        counts = np.bincount(src, weights=mass, minlength=len(slots))
        remaining = counts[a] - _prefix(a, mass[move], len(slots))
        take = (size == 0) | (
            (sent <= -excess[a ^ 1])
            & (sent <= load[a] - floor[a])
            & (remaining >= np.minimum(slots[a], counts[a]))
            & ((gain[move] > 0) | (sent - size < excess[a]))
        )
        side[move[take]] ^= 1
    return side


def _recursive(graph, area, k, cap, passes, rng, vcycles, high):
    mean = area.sum() / k
    part = np.zeros(len(area), np.int64)
    rounds = min(passes, 3 if high or vcycles == 2 else 2)
    for slots in _split_plan(k):
        parents = len(slots) // 2
        g = graph if parents == 1 else _internal(graph, part)
        p, size = part, area
        mass = (area > 0).astype(np.int64)
        levels = []
        # All edges are internal, so contractions cannot cross a branch.
        while len(size) > 40 * parents and len(g.weights) and len(levels) < _MAX_LEVELS:
            bound = min(mean * (k // parents) / 16, size.mean() * 5)
            a, b = _links(g, size, bound, rng, None, True)
            parent = _contract(size, a, b, bound, 32 * parents)
            n = int(parent.max()) + 1
            if n > 0.95 * len(size):
                break
            levels.append((g, size, mass, p, parent))
            mass = np.bincount(parent, weights=mass).astype(np.int64)
            size = np.bincount(parent, weights=size)
            g = _compact(g.nets, parent[g.net_nodes], g.weights, n)
            coarse = np.empty(n, np.int64)
            coarse[parent] = p
            p = coarse

        # Keep strongly connected blocks consecutive through the split.
        order = np.arange(len(size))
        if len(g.weights):
            bound = mean * max(1, k // (2 * parents))
            a, b = _links(g, size, bound, rng, None, False)
            groups = _contract(size, a, b, bound, parents)
            rank = np.argsort(-np.bincount(groups, weights=size), kind="stable")
            order = np.argsort(np.argsort(rank)[groups], kind="stable")
        side = _seed_sides(order, p, size, mass, slots)
        floor = mean * slots * 0.85
        budget = np.minimum(cap * slots, mean * (slots + 0.08 * np.sqrt(slots)))
        while True:
            side = _two_way(g, p, side, size, mass, slots, budget, floor, rounds)
            if not levels:
                break
            g, size, mass, p, parent = levels.pop()
            side = side[parent]
        child = 2 * part + side
        # Recut overflowing or underfilled sibling pairs at cell resolution.
        load = np.bincount(child, weights=area, minlength=len(slots))
        bad = ((load > budget) | (load < floor)).reshape(-1, 2).any(axis=1)
        if bad.any():
            idx = np.flatnonzero(bad[part])
            order = np.argsort(side[idx], kind="stable")
            side[idx] = _seed_sides(order, part[idx], area[idx], mass[idx], slots)
            child = 2 * part + side
        part = (np.cumsum(slots > 0) - 1)[child]

    _balance(part, area, k, cap)
    load = _loads(part, area, k)
    if load.min() < 0.6 * mean or load.max() > cap:
        part = _pack(np.argsort(part, kind="stable"), area, k, cap)
    if not passes:
        return part
    return _partition(graph, area, k, cap, min(passes, vcycles), rng, False, part, 0.6 * mean)


def _fold(ptr, pins, mapping, k):
    """Count cuts before collapsing parallel nets. Never expand global cliques."""
    degree = np.diff(ptr)
    total = int(np.count_nonzero(degree >= 2))
    n = int(mapping.max()) + 1
    net = np.repeat(np.arange(len(degree)), degree)
    mapped = mapping[pins]
    std_total = int((np.bincount(net[mapped < k]) >= 2).sum())
    net, nodes = np.divmod(_unique_keys(net * n + mapped), n)
    std_cut = int((np.bincount(net[nodes < k]) >= 2).sum())
    counts = np.bincount(net, minlength=len(degree))
    cuts = counts >= 2
    cut = int(cuts.sum())
    connectivity = int(counts[cuts].sum()) - cut
    nodes = nodes[cuts[net]]
    counts = counts[cuts]
    # Vectorize the common two-pin case, hash only larger pin sets.
    pair = counts == 2
    is_pair = np.repeat(pair, counts)
    pairs = nodes[is_pair].reshape(-1, 2)
    u, v = np.divmod(_unique_keys(pairs[:, 0] * n + pairs[:, 1]), n)
    larger = nodes[~is_pair].tolist()
    offsets = _ptr(counts[~pair]).tolist()
    sets = dict.fromkeys(tuple(larger[i:j]) for i, j in pairwise(offsets))
    lengths = np.fromiter(map(len, sets), np.int64, count=len(sets))
    rest = np.fromiter(chain.from_iterable(sets), np.int64, count=int(lengths.sum()))
    coarse_ptr = _ptr(np.r_[np.full(len(u), 2), lengths])
    coarse_nodes = np.concatenate((np.column_stack((u, v)).ravel(), rest))
    starts = coarse_ptr[:-1]
    spoke = np.ones(len(coarse_nodes), bool)
    spoke[starts] = False
    hub = np.repeat(coarse_nodes[starts], np.diff(coarse_ptr) - 1)
    a, b = np.divmod(_unique_keys(hub * n + coarse_nodes[spoke]), n)
    edges = np.array([np.r_[a, b], np.r_[b, a]])
    metrics = {
        "std_cell_hyperedge_cut": std_cut,
        "std_cell_multi_pin_nets": std_total,
        "std_cell_cut_ratio": std_cut / std_total if std_total else 0.0,
        "hyperedge_cut": cut,
        "total_multi_pin_nets": total,
        "cut_ratio": cut / total if total else 0.0,
        "connectivity_lambda_minus_1": connectivity,
    }
    return coarse_ptr, coarse_nodes, edges, metrics


def _backend(device, override):
    if device not in ("cpu", "auto", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if override not in (None, "cpu"):
        raise ValueError("Only _device='cpu' is supported for tensor testing")
    if override is None and device == "cpu":
        return None
    try:
        import torch
    except (ImportError, OSError) as exc:
        if device == "auto" and override is None:
            return None
        raise ValueError("CUDA requires a CUDA-enabled PyTorch installation") from exc
    if override == "cpu" or torch.cuda.is_available():
        from . import fast_cluster_gpu

        return fast_cluster_gpu
    if device == "cuda":
        raise ValueError("CUDA requested but torch.cuda.is_available() is false")
    return None


def cluster_hypergraph(
    node_areas,
    net_ptr,
    net_nodes,
    is_fixed_or_macro,
    num_clusters,
    *,
    max_net_degree=50,
    ub_factor=10.0,
    refine_passes=3,
    seed=42,
    positions=None,
    algorithm="hypergraph",
    device: str = "auto",
    quality_mode: str = "balanced",
    macro_aware: bool = True,
    vcycles: int | None = None,
    _device=None,
):
    """Partition movable cells under a percentage upper bound on mean area.

    device="cpu" never imports torch. "auto" selects CUDA when available.
    "fast" uses direct K-way partitioning. Balanced and high quality use
    recursive bisection for K > 2 followed by a global V-cycle. Preserved
    nodes are zero-area hubs unless macro_aware is false. Both the original
    and movable-only cut ratios include nets above max_net_degree.

    Raises ValueError if no feasible packing is found. Exact constrained bin
    packing is NP-hard. Preserved nodes have no effect on the capacity.
    """
    start = perf_counter()
    areas = np.asarray(node_areas, float)
    fixed = np.asarray(is_fixed_or_macro, bool)
    ptr = np.asarray(net_ptr, dtype=np.int64)
    pins = np.asarray(net_nodes, dtype=np.int64)
    if areas.ndim != 1 or fixed.shape != areas.shape or not np.isfinite(areas).all():
        raise ValueError("Expected finite 1-D areas and a matching fixed mask")
    if (
        ptr.ndim != 1
        or not ptr.size
        or ptr[0]
        or pins.ndim != 1
        or ptr[-1] != len(pins)
        or (np.diff(ptr) < 0).any()
        or (pins < 0).any()
        or (pins >= len(areas)).any()
    ):
        raise ValueError("Invalid net CSR")
    area = areas[~fixed]
    n = len(area)
    if not isinstance(num_clusters, (int, np.integer)) or not 1 <= num_clusters <= n:
        raise ValueError("num_clusters must be between 1 and the number of standard cells")
    k = int(num_clusters)
    if (area <= 0).any() or (areas < 0).any() or ub_factor < 0 or not np.isfinite(ub_factor):
        raise ValueError("Need positive standard cell areas and nonnegative finite ub_factor")
    if max_net_degree < 0 or refine_passes < 0:
        raise ValueError("Negative max_net_degree or refine_passes")
    if algorithm not in ("hypergraph", "spatial_topo"):
        raise ValueError("Unknown algorithm")
    pos = None
    if positions is not None:
        pos = np.asarray(positions, float)
        if pos.shape != (len(areas), 2) or not np.isfinite(pos).all():
            raise ValueError("Expected finite positions of shape (N, 2)")
        pos = pos[~fixed]
    if algorithm == "spatial_topo" and pos is None:
        raise ValueError("spatial_topo requires positions")
    if quality_mode not in ("fast", "balanced", "high"):
        raise ValueError("quality_mode must be fast, balanced or high")
    if vcycles is None:
        vcycles = 2 if quality_mode == "high" else 1
    if vcycles not in (1, 2):
        raise ValueError("vcycles must be 1 or 2")
    backend = _backend(device, _device)
    high = quality_mode == "high"
    fast = quality_mode == "fast"
    if fast:
        refine_passes = min(refine_passes, 1)
    mean = area.sum() / k
    cap = mean * (1 + ub_factor / 100)
    # Allow only roundoff in sums of floating-point physical dimensions.
    cap += 16 * np.finfo(float).eps * cap
    if area.max() > cap:
        raise ValueError("Single standard cell exceeds area cap")
    if backend is not None:
        engine = backend.TensorPartitioner(
            ptr,
            pins,
            ~fixed,
            area,
            k,
            cap,
            max_net_degree,
            seed,
            _device or "cuda",
            macro_aware=macro_aware,
        )
        labels = engine.partition(algorithm, pos, refine_passes, fast, vcycles, high=high)
    elif k == 1 or k == n:
        labels = np.arange(n) % k
    else:
        graph = _incidence(ptr, pins, ~fixed, max_net_degree, macro_aware)
        full = np.pad(area, (0, len(areas) - n)) if macro_aware and fixed.any() else area
        rng = np.random.default_rng(seed)
        if algorithm == "hypergraph":
            if not graph.weights.size:
                labels = _pack(np.arange(n), area, k, cap)
            elif not fast and k > 2:
                labels = _recursive(graph, full, k, cap, refine_passes, rng, vcycles, high)
            else:
                labels = _partition(graph, full, k, cap, refine_passes, rng, fast)
                if vcycles == 2 and refine_passes:
                    labels = _partition(graph, full, k, cap, refine_passes, rng, fast, labels)
        else:
            labels = _pack(_morton(pos), area, k, cap)
            _spatial_update(labels, area, pos, k, cap)
            if len(full) > n:
                labels = np.pad(labels, (0, len(full) - n))
            labels = _refine(graph, labels, full, k, cap, refine_passes, rng)
        labels = labels[:n]
        del graph
    load = _loads(labels, area, k)
    if load.min() <= 0 or load.max() > cap:
        # Use original cell areas for the final capacity check on both backends.
        labels = _tight_pack(area, k, cap)
        if labels is None:
            raise ValueError("Could not pack cells within area cap. Increase ub_factor or reduce K")
        load = _loads(labels, area, k)
        if backend is not None:
            engine.labels = engine.labels.new_tensor(labels)
    mid = perf_counter()
    counts = np.bincount(labels, minlength=k)
    if not counts.all() or load.max() > cap:
        raise ValueError("Could not pack cells within area cap. Increase ub_factor or reduce K")
    centers = None if pos is None else _centers(labels, area, pos, load)
    sizes = np.repeat(np.sqrt(load)[:, None], 2, axis=1)
    preserved = len(areas) - n
    mapping = np.empty(len(areas), np.int64)
    mapping[~fixed] = labels
    mapping[fixed] = k + np.arange(preserved)
    if backend is None:
        coarse_ptr, coarse_nodes, edges, metrics = _fold(ptr, pins, mapping, k)
    else:
        coarse_ptr, coarse_nodes, edges, metrics = engine.fold()
    affinity = _macro_affinity(coarse_ptr, coarse_nodes, k, preserved)
    end = perf_counter()
    metrics.update(
        avg_clusters_per_macro=affinity,
        algorithm=algorithm,
        device=("cpu" if backend is None else _device or "cuda"),
        quality_mode=quality_mode,
        num_raw_nodes=len(areas),
        num_std_cells=n,
        num_preserved_macros_ports=preserved,
        num_clusters=k,
        compression_ratio=len(areas) / (k + preserved),
        area_imbalance=max(0.0, float((load.max() - mean) / mean)),
        empty_clusters=0,
        parse_ms=0.0,
        cluster_ms=(mid - start) * 1000,
        fold_ms=(end - mid) * 1000,
        total_ms=(end - start) * 1000,
    )
    return ClusterResult(
        labels,
        mapping,
        load,
        sizes,
        counts,
        centers,
        coarse_ptr,
        coarse_nodes,
        edges,
        metrics,
    )


def _with_parse(graph, k, start, options):
    elapsed = (perf_counter() - start) * 1000
    result = cluster_hypergraph(*graph[:4], k, positions=graph.positions, **options)
    result.metrics["parse_ms"] = elapsed
    result.metrics["total_ms"] += elapsed
    return result


def cluster_bookshelf(
    aux_path,
    num_clusters,
    *,
    macro_height_factor=2.0,
    device: str = "auto",
    quality_mode: str = "balanced",
    macro_aware: bool = True,
    **options,
):
    start = perf_counter()
    graph = read_bookshelf_hypergraph(aux_path, macro_height_factor)
    return _with_parse(
        graph,
        num_clusters,
        start,
        dict(options, device=device, quality_mode=quality_mode, macro_aware=macro_aware),
    )


def cluster_layout_sample(
    sample,
    num_clusters,
    *,
    device: str = "auto",
    quality_mode: str = "balanced",
    macro_aware: bool = True,
    **options,
):
    """Accept a LayoutSample or a layout_generator NPZ path."""
    start = perf_counter()
    if isinstance(sample, (str, Path)):
        from layout_generator.exporter import load_npz

        sample = load_npz(sample)
    m = sample.num_nets
    graph = BookshelfHypergraph(
        sample.sizes.astype(float).prod(axis=1),
        np.arange(0, 2 * m + 1, 2),
        sample.edge_index[:, :m].T.ravel(),
        sample.is_macro | sample.is_ports,
        sample.positions,
    )
    return _with_parse(
        graph,
        num_clusters,
        start,
        dict(options, device=device, quality_mode=quality_mode, macro_aware=macro_aware),
    )


def export_cluster_result(result, out_dir):
    """Write metrics, pickle-free arrays and the standard-cell cluster layout CSV."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cluster_summary.json").write_text(
        json.dumps(result.metrics, indent=2, allow_nan=False) + "\n"
    )
    arrays = {
        f.name: getattr(result, f.name)
        for f in fields(result)
        if isinstance(getattr(result, f.name), np.ndarray)
    }
    np.savez(out / "cluster_graph.npz", **arrays)
    pos = result.cluster_positions
    if pos is None:
        pos = np.zeros_like(result.cluster_sizes)
    with (out / "cluster_layout.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cluster_id", "x", "y", "width", "height", "standard_cell_count"])
        for i, count in enumerate(result.cluster_cell_counts):
            writer.writerow([i, *pos[i], *result.cluster_sizes[i], count])
