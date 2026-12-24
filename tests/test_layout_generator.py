"""End-to-end fixtures plus independent geometry, graph, and serialization oracles."""

import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, replace
from itertools import combinations
from time import perf_counter

import numpy as np
import pytest

from layout_generator import (
    EcoConfig,
    LayoutGenConfig,
    apply_eco,
    assert_legal,
    generate_eco_sequence,
    generate_layout,
    place,
    verify_layout,
)
from layout_generator.cli import main
from layout_generator.config import EVENTS, PRESETS
from layout_generator.dynamic_eco import LocalLegalizer
from layout_generator.exporter import (
    export_bookshelf,
    export_def,
    export_json,
    export_npz,
    export_pyg,
    load_npz,
)
from layout_generator.netlist import _neighbors, generate_netlist, pins
from layout_generator.placer import SpatialGrid, geometry
from layout_generator.visualizer import visualize


@pytest.fixture(params=["small_v1", "mixed_macro_cell"])
def sample(request):
    return generate_layout(LayoutGenConfig.preset(request.param, seed=71))


def check_graph(s):
    n, e = s.num_nodes, s.num_nets
    assert s.positions.shape == s.sizes.shape == (n, 2)
    assert s.positions.dtype == s.sizes.dtype == s.edge_attr.dtype == np.float32
    assert s.is_ports.shape == s.is_macro.shape == (n,)
    assert s.is_ports.dtype == s.is_macro.dtype == bool
    assert s.edge_index.dtype == np.int64
    assert s.edge_index.shape == (2, 2 * e) and s.edge_attr.shape == (2 * e, 4)
    a, b = s.edge_pins
    assert len(set(zip(a, b))) == e
    assert s.pin_is_source[a].all() and not s.pin_is_source[b].any()
    assert s.pin_offsets.shape == (len(s.pin_owner), 2)
    assert (np.bincount(s.pin_owner, minlength=n) >= 2).all()
    assert np.all(abs(s.pin_offsets) <= s.sizes[s.pin_owner] / 2)
    assert np.all(s.edge_index[0] != s.edge_index[1])
    assert np.all(np.bincount(s.edge_index[0], minlength=n) > 0)
    np.testing.assert_array_equal(s.edge_index[:, :e], s.pin_owner[s.edge_pins])
    np.testing.assert_array_equal(s.edge_index[:, e:], s.edge_index[::-1, :e])
    np.testing.assert_array_equal(s.edge_attr[:e], s.pin_offsets[s.edge_pins.T].reshape(e, 4))
    np.testing.assert_array_equal(
        s.edge_attr[e:], s.edge_attr[:e].reshape(e, 2, 2)[:, ::-1].reshape(e, 4)
    )
    xy = s.positions[s.pin_owner].astype(float) + s.pin_offsets
    assert assert_legal(s).hpwl == pytest.approx(np.abs(xy[a] - xy[b]).sum())


@pytest.mark.parametrize("preset", PRESETS)
def test_static(preset):
    cfg = LayoutGenConfig.preset(preset)
    s = generate_layout(cfg)
    assert s.num_nodes == cfg.num_nodes
    if preset == "large_2k":
        assert s.num_nodes >= 1500
    report = assert_legal(s)
    assert report.is_legal and report.isolated_node_count == 0
    assert report.overlap_pair_count == report.total_overlap_area == report.max_overlap_area == 0
    assert report.actual_density == s.actual_density == pytest.approx(cfg.target_density, abs=0.001)
    check_graph(s)
    if cfg.macro_ratio:
        assert cfg.placement_mode == "perimeter_macro"
        assert s.is_macro.sum() == round(s.num_nodes * cfg.macro_ratio)
        assert s.sizes[s.is_macro].prod(axis=1).mean() > s.sizes[~s.is_macro].prod(axis=1).mean()
        assert abs(s.positions[s.is_macro, 1]).mean() > abs(s.positions[~s.is_macro, 1]).mean()
        step = np.array([cfg.site_width, cfg.row_height])
        grid = (s.positions.astype(float) + 1 - s.sizes / 2) / step
        np.testing.assert_array_equal(grid, np.rint(grid))
    else:
        assert cfg.placement_mode == "recursive_2d"
        small, large = np.percentile(s.sizes.prod(axis=1), [10, 90])
        assert large > 15 * small


@pytest.mark.parametrize("mode", ["recursive_2d", "perimeter_macro", "shelf"])
@pytest.mark.parametrize("n,density", [(64, 0.6), (2048, 0.85), (1000, 0.90)])
def test_placement_modes(mode, n, density):
    cfg = LayoutGenConfig.preset(
        "small_v1", placement_mode=mode, num_nodes=n, macro_ratio=0.08, target_density=density
    )
    s = generate_layout(cfg)
    assert s.num_nodes == n and s.is_macro.sum() == round(0.08 * n)
    report = assert_legal(s)
    assert report.overlap_pair_count == report.out_of_bounds_count == 0
    assert report.actual_density == pytest.approx(density, abs=1e-5)


@pytest.mark.parametrize("mode", ["recursive_2d", "perimeter_macro"])
def test_dense_site_budget(mode):
    cfg = LayoutGenConfig(
        placement_mode=mode,
        num_nodes=600,
        macro_ratio=0.25,
        target_density=0.85,
        site_width=1 / 16,
        row_height=1 / 16,
    )
    s = place(cfg)
    assert len(s.positions) == cfg.num_nodes
    assert assert_legal(s).actual_density == round(0.85 * 32**2) / 32**2


@pytest.mark.parametrize("n", [1024, 2048])
def test_perimeter_edges_and_core(n):
    cfg = LayoutGenConfig.preset("mixed_macro_cell", target_density=0.85, num_nodes=n)
    s = place(cfg)
    assert_legal(s)
    lo, hi = s.positions - s.sizes / 2, s.positions + s.sizes / 2
    macro = s.is_macro
    for axis in (0, 1):
        middle = abs(s.positions[:, 1 - axis]) < 0.75
        low = macro & (lo[:, axis] == -1)
        high = macro & (hi[:, axis] == 1)
        assert (low & middle).sum() >= 2 and (high & middle).sum() >= 2
        assert hi[low, axis].max() + cfg.macro_clearance <= lo[~macro, axis].min()
        assert hi[~macro, axis].max() + cfg.macro_clearance <= lo[high, axis].min()
    assert np.all(s.sizes[~macro, 1] == cfg.row_height)
    gaps = np.abs(s.positions[macro, None] - s.positions) - (s.sizes[macro, None] + s.sizes) / 2
    separation = gaps.max(axis=2)
    separation[np.arange(macro.sum()), np.flatnonzero(macro)] = np.inf
    assert separation.min() >= cfg.macro_clearance


def test_recursive_geometry():
    cfg = LayoutGenConfig.preset("medium_v2", jitter=0)
    s = place(cfg)
    assert_legal(s)
    # Without positional jitter, shelves would still share a handful of y values.
    assert np.unique(s.positions[:, 1]).size > cfg.num_nodes // 2
    # Parallel cuts leave empty channels spanning the die.
    lo, hi = s.positions - s.sizes / 2, s.positions + s.sizes / 2
    for axis in (0, 1):
        order = np.argsort(lo[:, axis])
        end = np.maximum.accumulate(hi[order, axis])
        assert np.count_nonzero(lo[order[1:], axis] > end[:-1]) < 6
    rng = np.random.default_rng(cfg.seed)
    weights = np.exp(rng.uniform(np.log(cfg.min_size), np.log(cfg.max_size), cfg.num_nodes))
    expected = weights * (4 * cfg.target_density / weights.sum())
    np.testing.assert_allclose(s.sizes.prod(axis=1), expected, rtol=1e-4)


@pytest.mark.parametrize("density", [0.75, 0.82, 0.88, 0.90])
@pytest.mark.parametrize("seed", [0, 7, 1021])
def test_dense(seed, density):
    cfg = LayoutGenConfig(num_nodes=1000, seed=seed, target_density=density, macro_ratio=0.08)
    s = generate_layout(cfg)
    assert len(s.sizes) == 1000
    assert abs(assert_legal(s).actual_density - density) < 1e-5
    assert s.actual_density == np.prod(s.sizes.astype(float), axis=1).sum() / 4


@pytest.mark.parametrize("mode", ["uniform", "log_uniform", "clipped_exp"])
def test_grid_and_distributions(mode):
    cfg = LayoutGenConfig(
        num_nodes=1024,
        row_height=0.04,
        site_width=0.005,
        macro_ratio=0.25,
        target_density=0.88,
        aspect_distribution=mode,
        size_distribution=mode,
    )
    s = generate_layout(cfg)
    assert abs(assert_legal(s).actual_density - 0.88) < 0.002
    ll = s.positions.astype(float) - s.sizes / 2 + 1
    np.testing.assert_allclose(ll, np.rint(ll / [0.005, 0.04]) * [0.005, 0.04], atol=2e-7)


def test_reproducible(sample):
    other = generate_layout(sample.config)
    for key, value in vars(sample).items():
        np.testing.assert_array_equal(value, getattr(other, key))
    assert not np.array_equal(sample.positions, place(replace(sample.config, seed=20)).positions)


@pytest.mark.parametrize(
    "preset,n,budget",
    [("chipdiffusion_v1", 400, 0.15), ("chipdiffusion_v2", 1600, 0.35)],
)
def test_chipdiffusion(preset, n, budget):
    times, nets, lengths = [], [], []
    for seed in (0, 1, 2, 7, 42, 71, 1021):
        cfg = LayoutGenConfig.preset(preset, seed=seed)
        start = perf_counter()
        sample = generate_layout(cfg)
        times.append(perf_counter() - start)

        report = assert_legal(sample)
        assert sample.num_nodes == n
        assert report.isolated_node_count == 0
        assert report.actual_density == pytest.approx(0.82, abs=1e-7)
        sizes = sample.sizes.astype(float)
        assert np.all(sizes.min(axis=1) >= 0.25 * sizes.max(axis=1))
        area = sizes.prod(axis=1)
        assert area.max() / np.median(area) >= 20
        counts = np.bincount(sample.pin_owner)
        assert 12 <= counts.max() <= 64
        assert counts[area >= np.percentile(area, 95)].mean() > 2 * counts.mean()
        assert 6 <= 2 * sample.num_nets / n <= 13
        nets.append(sample.num_nets)
        lengths.append(report.hpwl / sample.num_nets)

    assert 7 <= 2 * np.mean(nets) / n <= 11
    if preset == "chipdiffusion_v1":
        assert 1400 <= np.mean(nets) <= 1800
    assert max(lengths) > 1.5 * min(lengths)
    assert np.median(times) < budget, times


def test_long_side_weights():
    # Disable the aspect floor to isolate the sampling law from slot trimming.
    cfg = LayoutGenConfig.preset("chipdiffusion_v1", size_scale=None, min_realized_aspect=0)
    rng = np.random.default_rng(cfg.seed)
    scale = np.sqrt(cfg.min_size * cfg.max_size)
    length = np.clip(rng.exponential(scale, cfg.num_nodes), cfg.min_size, cfg.max_size)
    weights = length**2 * rng.uniform(0.25, 1, cfg.num_nodes)
    expected = weights * (4 * cfg.target_density / weights.sum())
    np.testing.assert_allclose(place(cfg).sizes.prod(axis=1), expected, rtol=1e-3)


def test_binomial_pins():
    cfg = LayoutGenConfig.preset("chipdiffusion_v2")
    sizes = np.geomspace(0.001, 1, 64).reshape(-1, 2)
    trials = np.clip(np.ceil(315 * sizes.prod(axis=1) ** 0.65), 4, 128).astype(int)
    expected = np.clip(np.random.default_rng(37).binomial(trials, 0.5), 2, 64)
    owner, _, _ = pins(sizes, cfg, np.random.default_rng(37))
    np.testing.assert_array_equal(np.bincount(owner), expected)


@pytest.mark.parametrize("seed,eco_seed", [(0, 0), (1, 1), (4, 3), (42, 42)])
def test_chipdiffusion_eco(seed, eco_seed):
    sample = generate_layout(LayoutGenConfig.preset("chipdiffusion_v1", seed=seed))
    events = generate_eco_sequence(sample, EcoConfig(num_events=10, seed=eco_seed))
    for event in events:
        assert assert_legal(event.post).isolated_node_count == 0
        sizes = event.post.sizes
        assert np.all(sizes.min(axis=1) >= 0.25 * sizes.max(axis=1))


@pytest.mark.parametrize("mode", ["recursive_2d", "perimeter_macro"])
def test_aspect_snapped_grid(mode):
    cfg = LayoutGenConfig.preset(
        "chipdiffusion_v1", placement_mode=mode, macro_ratio=0.04, site_width=0.005, row_height=0.04
    )
    sample = place(cfg)
    assert assert_legal(sample).actual_density == pytest.approx(0.82, abs=0.0001)
    assert np.all(sample.sizes.min(axis=1) >= 0.25 * sample.sizes.max(axis=1))


def test_perimeter_aspect_compensation():
    cfg = LayoutGenConfig.preset(
        "chipdiffusion_v1", placement_mode="perimeter_macro", macro_ratio=0.15, seed=1
    )
    sample = place(cfg)
    assert assert_legal(sample).actual_density == pytest.approx(0.82, abs=1e-7)
    assert np.all(sample.sizes.min(axis=1) >= 0.25 * sample.sizes.max(axis=1))


def test_speed():
    start = perf_counter()
    sample = generate_layout(LayoutGenConfig(num_nodes=1000, target_density=0.82))
    elapsed = perf_counter() - start
    assert sample.config.placement_mode == "recursive_2d"
    assert sample.num_nodes == 1000 and elapsed < 0.5, elapsed


def test_sweep():
    p = np.array([[0, 0], [0.25, 0.25], [-0.75, 0], [1, 1]])
    s = np.array([[1, 1], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    r = verify_layout(p, s)
    assert r.overlap_pair_count == 1 and r.out_of_bounds_count == 1
    assert r.total_overlap_area == r.max_overlap_area == 0.25
    assert r.actual_density == 1.75 / 4
    with pytest.raises(AssertionError):
        assert_legal(r)
    assert verify_layout(np.zeros((3, 2)), np.ones((3, 2))).overlap_pair_count == 3
    assert_legal([[-0.5, 0], [0.5, 0]], [[1, 1], [1, 1]])
    assert_legal([[0.5 + 5e-10, 0]], [[1, 1]])
    assert not verify_layout([[0.5 + 2e-9, 0]], [[1, 1]]).is_legal


def test_sweep_reference():
    rng = np.random.default_rng(997)
    p = rng.uniform(-1, 1, (213, 2))
    s = rng.uniform(0.001, 0.52, p.shape)
    lower, upper = p - s / 2, p + s / 2
    areas = []
    for i, j in combinations(range(len(p)), 2):
        d = np.minimum(upper[i], upper[j]) - np.maximum(lower[i], lower[j])
        if np.all(d > 0) and d.prod() > 1e-9:
            areas.append(d.prod())
    report = verify_layout(p, s)
    assert report.overlap_pair_count == len(areas)
    assert report.total_overlap_area == pytest.approx(sum(areas))
    assert report.max_overlap_area == max(areas)


def test_pin_metrics(sample):
    p = [[-0.5, 0], [0.5, 0]]
    size = [[0.5, 0.5]] * 2
    edge = [[0, 1], [1, 0]]
    attr = [[0.125, 0, 0, 0.125], [0, 0.125, 0.125, 0]]
    assert assert_legal(p, size, edge, attr).hpwl == 1
    assert verify_layout(p, size, edge).hpwl == 1
    sample.pin_offsets[1] = 1.0
    assert verify_layout(sample).pin_out_of_cell_count == 1
    sample.edge_attr[0, 0] = 2
    assert not verify_layout(sample).is_legal


@pytest.mark.parametrize("radius", [0.01, 0.25, 0.74, 2.1])
def test_grid_join(radius):
    rng = np.random.default_rng(10)
    xy = rng.uniform(-1, 1, (153, 2))
    xy[:2] = [[-1, -1], [1, 1]]
    role = rng.random(len(xy)) < 0.5
    a, b = np.concatenate(list(_neighbors(xy, role, radius)), axis=1)
    mask = np.linalg.norm(xy[a] - xy[b], axis=1) <= radius
    ref = (
        (np.linalg.norm(xy[:, None] - xy[None, :], axis=2) <= radius)
        & role[:, None]
        & ~role[None, :]
    )
    assert sorted(zip(a[mask], b[mask])) == list(zip(*np.where(ref)))


def test_sparse_graph_and_repair():
    cfg = LayoutGenConfig(
        num_nodes=200,
        edge_probability=0,
        long_range_ratio=0,
        interior_pin_ratio=1,
        distance_metric="L2",
        edge_decay="linear",
    )
    layout = place(cfg)
    s = generate_netlist(layout, cfg)
    assert s.num_nets == 100
    check_graph(s)
    assert (abs(s.pin_offsets) < s.sizes[s.pin_owner] / 2).all()
    extra = generate_netlist(layout, replace(cfg, long_range_ratio=0.2))
    assert extra.num_nets == 125
    check_graph(extra)
    s = generate_layout(replace(cfg, edge_probability=1, interior_pin_ratio=0))
    assert np.any(np.abs(s.pin_offsets) == s.sizes[s.pin_owner] / 2, axis=1).all()
    assert s.num_nets > 100
    check_graph(s)


@pytest.mark.parametrize("op", EVENTS)
def test_eco(sample, op):
    original = {k: v.copy() for k, v in vars(sample).items() if isinstance(v, np.ndarray)}
    event = apply_eco(sample, op, seed=753)
    post, mapping = event.post, event.old_to_new_idx
    for k, v in original.items():
        np.testing.assert_array_equal(v, getattr(sample, k))
    assert event.pre_hpwl == assert_legal(sample).hpwl
    assert event.post_hpwl == assert_legal(post).hpwl
    check_graph(post)
    assert post.num_nodes == sample.num_nodes + (op == "add") - (op == "delete")
    assert event.changed_mask.shape == (post.num_nodes,) and event.changed_mask.any()
    assert mapping.shape == (sample.num_nodes,) and np.sum(mapping == -1) == (op == "delete")
    np.testing.assert_array_equal(
        mapping[mapping >= 0], np.arange(min(sample.num_nodes, post.num_nodes))
    )
    keep = (mapping >= 0) & ~event.changed_mask[mapping]
    np.testing.assert_array_equal(sample.positions[keep], post.positions[mapping[keep]])
    np.testing.assert_array_equal(sample.sizes[keep], post.sizes[mapping[keep]])
    if op == "rewire":
        np.testing.assert_array_equal(sample.positions, post.positions)
        assert not np.array_equal(sample.edge_pins, post.edge_pins)
    if op in ("resize", "replace"):
        assert (sample.sizes != post.sizes).any()
        assert (sample.pin_offsets != post.pin_offsets).any()
    if op == "add":
        assert event.changed_mask[-1]


@pytest.mark.parametrize("sequential", [False, True])
def test_sequence(sequential):
    sample = generate_layout(LayoutGenConfig.preset("mixed_macro_cell", target_density=0.88))
    events = generate_eco_sequence(sample, EcoConfig(num_events=10, sequential=sequential))
    for i, event in enumerate(events):
        assert event.event_type == EVENTS[i % 5]
        assert event.pre is (events[i - 1].post if sequential and i else sample)
        assert event.post_report.is_legal and event.post_report.isolated_node_count == 0
        check_graph(event.post)


def test_grid_projection():
    grid = SpatialGrid(4, (10, 10))
    grid.insert(0, (2, 2, 4, 4))
    assert grid.project((3, 3), np.array([2, 2]), np.array([10, 10])) in [(3, 4), (4, 3)]
    assert grid.project((1, 1), np.array([11, 2]), np.array([10, 10])) is None
    assert grid.project((3, 3), np.array([10, 10]), np.array([10, 10])) is None


def test_configs(tmp_path):
    path = tmp_path / "data.yaml"
    for cfg in (
        LayoutGenConfig.from_preset("large_2k"),
        LayoutGenConfig.preset("chipdiffusion_v1"),
        EcoConfig(),
    ):
        cfg.save_yaml(path)
        assert type(cfg).load_yaml(path) == cfg
        path.write_text(json.dumps(asdict(cfg)))
        assert type(cfg).from_yaml(path) == cfg
    path.write_text("---\n# test\nnum_nodes: 15\ntarget_density: .82\nedge_decay: linear\n")
    assert LayoutGenConfig.from_yaml(path) == LayoutGenConfig(
        num_nodes=15, target_density=0.82, edge_decay="linear"
    )
    path.write_text("seed: 2\nseed: 4")
    with pytest.raises(ValueError):
        LayoutGenConfig.load_yaml(path)


@pytest.mark.parametrize(
    "kw",
    [
        {"num_nodes": 1},
        {"target_density": 0.95},
        {"placement_mode": "grid"},
        {"size_mode": "unknown"},
        {"size_scale": 0},
        {"min_realized_aspect": -0.1},
        {"min_realized_aspect": 1.1},
        {"pins_mode": "unknown"},
        {"decay_scale_range": (0, 1)},
        {"decay_scale_range": (0.5, 0.2)},
        {"decay_scale_range": (0.01, float("inf"))},
        {"macro_ratio": -1},
        {"row_height": -1},
        {"edge_decay": "x"},
        {"min_aspect": 3},
        {"cutoff_radius": 0},
        {"rent_p": float("nan")},
        {"site_width": 3},
        {"site_width": 1, "row_height": 1},
    ],
)
def test_bad_config(kw):
    with pytest.raises(ValueError):
        generate_layout(LayoutGenConfig(**kw))


def test_shelf_archive_without_placement_mode(tmp_path):
    cfg = LayoutGenConfig(placement_mode="shelf", macro_ratio=0.08)
    sample = generate_layout(cfg)
    old_config = asdict(cfg)
    del old_config["placement_mode"]
    path = tmp_path / "no_mode.npz"
    np.savez(path, **{**vars(sample), "config": json.dumps(old_config)})
    restored = load_npz(path)
    assert restored.config == cfg
    np.testing.assert_array_equal(place(restored.config).positions, sample.positions)


def test_interchange(tmp_path, sample):
    base = tmp_path / "output" / "sample"
    archive = export_npz(sample, base)
    restored = load_npz(archive)
    for k, v in vars(sample).items():
        np.testing.assert_array_equal(v, getattr(restored, k))
    assert_legal(restored)
    summary = json.loads(export_json(sample, base).read_text())
    assert summary["is_legal"] and summary["hpwl"] == assert_legal(sample).hpwl
    aux = export_bookshelf(sample, base)
    companions = aux.read_text().split(" : ")[1].split()
    assert len(companions) == 5
    for name in companions:
        assert (aux.parent / name).stat().st_size > 0
    nodes = base.with_suffix(".nodes").read_text()
    pl = base.with_suffix(".pl").read_text()
    nets = base.with_suffix(".nets").read_text()
    assert nets.count("NetDegree : 2") == sample.num_nets
    assert f"NumPins : {2 * sample.num_nets}" in nets

    def geometry_fields(text):
        return np.array(re.findall(r"^c\d+ (\d+) (\d+)", text, re.MULTILINE), float)

    lo, sizes = geometry_fields(pl), geometry_fields(nodes)
    assert len(lo) == len(sizes) == sample.num_nodes
    assert_legal((lo + sizes / 2) / 1_024_000 - 1, sizes / 1_024_000)
    text = export_def(sample, base).read_text()
    assert "VERSION 5.8 ;" in text and "DIEAREA ( 0 0 ) ( 2048000 2048000 ) ;" in text
    assert f"COMPONENTS {sample.num_nodes} ;" in text and f"NETS {sample.num_nets} ;" in text
    assert text.count("+ PLACED") == sample.num_nodes and text.count("- n") == sample.num_nets
    assert text.endswith("END DESIGN\n")
    np.testing.assert_array_equal(
        lo, np.array(re.findall(r"PLACED \( (\d+) (\d+) \)", text), float)
    )
    with pytest.raises(ValueError):
        export_def(sample, base, scale=1)


def test_figure(tmp_path, sample, monkeypatch):
    if "MPLCONFIGDIR" not in os.environ:
        monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    event = apply_eco(sample, "delete")
    for name, s, ev in [
        ("diff", event.post, event),
        ("mixed", generate_layout(LayoutGenConfig.preset("mixed_macro_cell")), None),
    ]:
        path = visualize(s, tmp_path / (name + ".png"), event=ev, show_nets=True, dpi=120)
        assert path.read_bytes().startswith(b"\x89PNG") and path.stat().st_size > 5000


@pytest.mark.filterwarnings(
    "ignore:.*torch.jit.script.*deprecated:DeprecationWarning:torch.jit._script"
)
def test_optional_export(tmp_path, sample):
    import importlib.util

    if not all(importlib.util.find_spec(name) for name in ("torch", "torch_geometric")):
        with pytest.raises(ImportError):
            export_pyg(sample, tmp_path / "missing")
        return
    import torch

    path = export_pyg(sample, tmp_path / "graph")
    positions, data = torch.load(path, weights_only=False)
    np.testing.assert_array_equal(positions.numpy(), sample.positions)
    for name, values in [
        ("x", sample.sizes),
        ("edge_index", sample.edge_index),
        ("edge_attr", sample.edge_attr),
        ("is_ports", sample.is_ports),
    ]:
        np.testing.assert_array_equal(getattr(data, name).numpy(), values)
    assert data.metadata["is_legal"]
    assert data.metadata["config"]["placement_mode"] == sample.config.placement_mode
    np.testing.assert_array_equal(data.is_macro.numpy(), sample.is_macro)


def test_cli(tmp_path, capsys):
    generate = ["generate", "--placement-mode", "shelf", "--formats", "npz,json", "def"]
    assert main([*generate, "--output", str(tmp_path)]) == 0
    capsys.readouterr()
    path = tmp_path / "layout_00000.npz"
    assert load_npz(path).config.placement_mode == "shelf"
    assert main(["verify", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["is_legal"]
    assert (
        main(["generate-eco", "--input", str(path), "--independent", "--output", str(tmp_path)])
        == 0
    )
    manifest = json.loads((tmp_path / "events.json").read_text())
    assert len(manifest["events"]) == 5 and not manifest["config"]["sequential"]
    for e in manifest["events"]:
        post = load_npz(tmp_path / e["path"])
        assert assert_legal(post).hpwl == e["post_report"]["hpwl"]
        with np.load(tmp_path / e["path"], allow_pickle=False) as data:
            assert data["changed_mask"].any() and len(data["old_to_new_idx"]) == 128
    benchmark = ["benchmark", "--placement-mode", "recursive_2d", "--preset", "mixed_macro_cell"]
    assert main([*benchmark, "--num-nodes", "128", "--num-samples", "2"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(result["seconds"]) == 2
    assert result["last"]["config"]["placement_mode"] == "recursive_2d"
    with pytest.raises(SystemExit):
        main(["generate", "--workers", "0"])
    with pytest.raises(SystemExit):
        main(["generate", "--formats", "other"])


def test_workers(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "layout_generator",
            "generate",
            "--output",
            str(tmp_path),
            "--num-samples",
            "3",
            "--workers",
            "2",
            "--preset",
            "small_v1",
        ],
        capture_output=True,
        check=True,
        timeout=35,
    )
    layouts = [load_npz(p) for p in sorted(tmp_path.glob("*.npz"))]
    assert [s.config.seed for s in layouts] == [42, 43, 44]
    for s in layouts:
        np.testing.assert_array_equal(s.positions, generate_layout(s.config).positions)


def test_invalid_inputs(sample):
    with pytest.raises(ValueError):
        EcoConfig(event_types=("other",))
    with pytest.raises(ValueError):
        apply_eco(sample, "other")
    with pytest.raises(ValueError):
        apply_eco(generate_layout(LayoutGenConfig(num_nodes=2)), "delete")
    with pytest.raises(ValueError):
        verify_layout([[1, 1]], [[0, 0]])
    with pytest.raises(ValueError):
        verify_layout(sample.positions, sample.sizes, [[0], [sample.num_nodes]])
    with pytest.raises(ValueError):
        verify_layout(sample.positions, sample.sizes, [[0], [1]], [[0, 0]])
    with pytest.raises(ValueError):
        verify_layout(replace(sample, pin_owner=sample.pin_owner - 1))
    with pytest.raises(ValueError):
        geometry(np.zeros(2, int), np.ones(2, int), np.array([1e-10, 1e-10]))


def test_tiny_grid():
    cfg = LayoutGenConfig(
        num_nodes=4,
        site_width=1,
        row_height=1,
        edge_probability=0,
        long_range_ratio=0,
        target_density=0.9,
    )
    full = generate_layout(cfg)
    for op in ("add", "resize"):
        with pytest.raises(ValueError, match="No free"):
            apply_eco(full, op)
    almost = generate_layout(replace(cfg, num_nodes=3))
    assert apply_eco(almost, "resize", seed=0).post_report.is_legal
    two = generate_layout(replace(cfg, num_nodes=2, max_pins=2))
    reversed_net = apply_eco(two, "rewire")
    np.testing.assert_array_equal(reversed_net.post.edge_index, two.edge_index[::-1])
    complete = generate_layout(
        replace(cfg, num_nodes=2, max_pins=2, edge_probability=1, decay_scale=1e20)
    )
    with pytest.raises(ValueError, match="alternative"):
        apply_eco(complete, "rewire")


def test_coarse_clearance():
    cfg = LayoutGenConfig(
        num_nodes=512, site_width=0.025, row_height=0.01, macro_ratio=0.6, target_density=0.9
    )
    assert assert_legal(generate_layout(cfg)).actual_density == pytest.approx(0.9, abs=0.005)


def test_parallel_cli_and_plot(tmp_path, monkeypatch):
    if "MPLCONFIGDIR" not in os.environ:
        monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    assert main(["generate", "--workers", "2", "--output", str(tmp_path)]) == 0
    assert main(["generate-eco", "--output", str(tmp_path), "--num-events", "1", "--png"]) == 0
    assert (tmp_path / "eco_00000_add.png").exists()


def test_entrypoint(monkeypatch, capsys):
    import runpy

    with pytest.raises(SystemExit) as help_exit:
        main(["--help"])
    assert help_exit.value.code == 0
    assert "cdk-gen " in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["cdk-gen", "benchmark"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("layout_generator", run_name="__main__")
    assert exc.value.code == 0
    assert json.loads(capsys.readouterr().out)["last"]["is_legal"]


def test_narrow_slot_add():
    cfg = LayoutGenConfig(num_nodes=2, site_width=0.01, row_height=0.01)
    # Two blocks separated by one empty column, too thin for a scaled replica.
    sample = replace(
        generate_layout(cfg),
        positions=np.array([[-0.5, 0], [0.505, 0]], np.float32),
        sizes=np.array([[1, 2], [0.99, 2]], np.float32),
    )
    pos, size = LocalLegalizer(sample).edit(0, True, np.random.default_rng(21))
    np.testing.assert_allclose(pos[0], 0.005)
    np.testing.assert_allclose(size, [0.01, 0.01], atol=1e-7)


@pytest.mark.parametrize("mode", ["recursive_2d", "perimeter_macro", "shelf"])
def test_partition_guards(monkeypatch, mode):
    from layout_generator import placer

    with pytest.raises(ValueError, match="coarse"):
        placer._allocate(1, [0.3, 0.7])

    def coincident(lo, _span, _step):
        return np.zeros_like(lo, np.float32), np.ones_like(lo, np.float32)

    monkeypatch.setattr(placer, "geometry", coincident)
    with pytest.raises(ArithmeticError, match="Overlapping"):
        placer.place(LayoutGenConfig(placement_mode=mode, macro_ratio=0.1))


def test_bookshelf_pitch(tmp_path):
    s = generate_layout(LayoutGenConfig.preset("mixed_macro_cell"))
    aux = export_bookshelf(s, tmp_path / "snapped")
    scl = aux.with_suffix(".scl").read_text()
    assert "NumRows : 64" in scl and "Sitewidth : 1000" in scl and "Height : 32000" in scl
    grid = np.array(
        re.findall(r"^c\d+ (\d+) (\d+)", aux.with_suffix(".pl").read_text(), re.MULTILINE), int
    )
    assert not (grid % [1000, 32000]).any()
