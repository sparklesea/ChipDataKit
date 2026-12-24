"""Independent raw-net, area, file-format and performance checks."""

import csv
import itertools
import json
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest

from data_processor import (
    cluster_bookshelf,
    cluster_hypergraph,
    cluster_layout_sample,
    export_cluster_result,
    read_bookshelf_hypergraph,
)
from data_processor.cli import main
from layout_generator import LayoutGenConfig, generate_layout
from layout_generator.exporter import export_bookshelf, export_npz


def check_partition(result, areas, fixed, k, positions=None, ub=10):
    ids = result.node_to_clustered_id
    labels = result.labels
    m = result.metrics
    assert m["num_raw_nodes"] == ids.size == areas.size
    assert m["num_std_cells"] == labels.size == (~fixed).sum()
    assert m["num_preserved_macros_ports"] == fixed.sum()
    assert m["num_clusters"] == k
    np.testing.assert_array_equal(ids[~fixed], labels)
    np.testing.assert_array_equal(ids[fixed], k + np.arange(fixed.sum()))
    np.testing.assert_array_equal(np.unique(labels), np.arange(k))
    assert result.cluster_cell_counts.sum() == labels.size
    assert m["empty_clusters"] == 0
    assert m["area_imbalance"] <= ub / 100 + 1e-12
    assert m["compression_ratio"] == areas.size / (k + fixed.sum())
    np.testing.assert_allclose(
        result.cluster_sizes**2, result.cluster_areas[:, None].repeat(2, axis=1)
    )
    assert result.cluster_areas.sum() == pytest.approx(areas[~fixed].sum())
    assert (result.cluster_positions is None) == (positions is None)
    for i in range(k):
        cells = ids == i
        assert result.cluster_cell_counts[i] == cells.sum()
        assert result.cluster_areas[i] == pytest.approx(areas[cells].sum())
        if positions is not None:
            np.testing.assert_allclose(
                result.cluster_positions[i], np.average(positions[cells], 0, weights=areas[cells])
            )
    assert min(m["parse_ms"], m["cluster_ms"], m["fold_ms"]) >= 0
    assert m["total_ms"] == pytest.approx(sum(m[s + "_ms"] for s in ("parse", "cluster", "fold")))


def check_fold(result, ptr, pins):
    ids = result.node_to_clustered_id
    mapped = [frozenset(ids[pins[i:j]]) for i, j in itertools.pairwise(ptr)]
    cuts = [net for net in mapped if len(net) > 1]
    total = sum(j - i >= 2 for i, j in itertools.pairwise(ptr))
    m = result.metrics
    assert m["hyperedge_cut"] == len(cuts)
    assert m["total_multi_pin_nets"] == total
    assert m["cut_ratio"] == (len(cuts) / total if total else 0)
    assert m["connectivity_lambda_minus_1"] == sum(len(net) - 1 for net in cuts)
    offsets, nodes = result.coarse_net_ptr, result.coarse_net_nodes
    assert offsets[0] == 0 and offsets[-1] == len(nodes)
    folded = [nodes[i:j].tolist() for i, j in itertools.pairwise(offsets)]
    assert len(folded) == len(set(cuts))
    assert all(row == sorted(set(row)) for row in folded)
    assert set(map(frozenset, folded)) == set(cuts)
    edges = result.coarse_edge_index
    expected = {(min(net), cell) for net in cuts for cell in net if cell != min(net)}
    expected |= {(b, a) for a, b in expected}
    assert edges.shape == (2, len(expected))
    assert set(map(tuple, edges.T)) == expected


@pytest.mark.parametrize("algorithm", ["hypergraph", "spatial_topo"])
def test_structured_10k(algorithm):
    rng = np.random.default_rng(21)
    n, k = 10_000, 100
    ids = rng.permutation(n)
    nets = 100 * rng.integers(k, size=(30_000, 1)) + rng.integers(100, size=(30_000, 3))
    nets[::50, 0] = rng.integers(n, size=600)
    nets = ids[nets]
    pos = np.empty((n, 2))
    community = np.arange(n) // 100
    pos[ids] = np.column_stack((community % 10, community // 10)) + rng.random((n, 2)) * 0.01
    areas = np.ones(n)
    fixed = np.zeros(n, bool)
    ptr = np.arange(len(nets) + 1) * 3
    start = perf_counter()
    r = cluster_hypergraph(
        areas,
        ptr,
        nets.ravel(),
        fixed,
        k,
        algorithm=algorithm,
        positions=pos if algorithm == "spatial_topo" else None,
    )
    assert perf_counter() - start < 0.8
    assert r.cluster_areas.sum() == areas.sum()
    check_partition(r, areas, fixed, k, pos if algorithm == "spatial_topo" else None)
    random = rng.permutation(n) % k
    assert r.metrics["hyperedge_cut"] < 0.5 * np.count_nonzero(np.ptp(random[nets], axis=1))
    check_fold(r, ptr, nets.ravel())


@pytest.fixture
def aux(tmp_path):
    path = tmp_path / "tiny.aux"
    path.write_text("RowBasedPlacement : tiny.nodes tiny.pl tiny.nets\n")
    path.with_suffix(".nodes").write_text(
        "UCLA nodes 1.0\n# test\nNumNodes : 7\nNumTerminals : 1\n"
        "a 1 2\nt 0 0 terminal\nb 1 2\nf 2 2\nc 2 2\nh 4 5\nd 1 4\n"
    )
    path.with_suffix(".pl").write_text(
        "UCLA pl 1.0\nt 50 0 : N\nb 2 3 : N\na -2 0 : N\nf 0 0 : N /FIXED_NI\n"
        "c 5 5 : N\nd 0 9 : N\nh 4 0 : N\n"
    )
    path.with_suffix(".nets").write_text(
        "UCLA nets 1.0\nNumNets : 6\nNumPins : 18\n\n# test\n"
        "NetDegree : 2 first\na O : 0 0\nb I\nNetDegree : 2\nc\nd\n"
        "NetDegree : 3\na\nt\nf\nNetDegree : 3\nf\nt\na\n"
        "NetDegree : 1\nb\nNetDegree : 7 clk\na\nb\nc\nd\nf\nh\nt\n"
    )
    return path


def test_bookshelf_tags_and_global_nets(aux):
    g = read_bookshelf_hypergraph(aux)
    np.testing.assert_array_equal(g.is_fixed_or_macro, [0, 1, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(g.positions[0], [-1.5, 1])
    assert read_bookshelf_hypergraph(aux, None).is_fixed_or_macro.sum() == 2
    r = cluster_bookshelf(aux, 2, max_net_degree=2, ub_factor=40)
    check_partition(r, g.node_areas, g.is_fixed_or_macro, 2, g.positions, 40)
    check_fold(r, g.net_ptr, g.net_nodes)
    assert r.metrics["hyperedge_cut"] == 3
    assert r.metrics["connectivity_lambda_minus_1"] == 8
    assert len(r.coarse_net_ptr) == 3


@pytest.mark.parametrize(
    "ext,old,new",
    [
        ("aux", "tiny.pl", ""),
        ("nodes", "NumNodes", "Bad"),
        ("nodes", "d 1", "a 1"),
        ("nodes", "7", "8"),
        ("pl", "h 4", "h nan"),
        ("nets", "2 first", "3 first"),
        ("nets", "2 first", "1 first"),
        ("nets", "18", "19"),
    ],
)
def test_bad_bookshelf(aux, ext, old, new):
    path = aux.with_suffix("." + ext)
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(ValueError):
        read_bookshelf_hypergraph(aux)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_no_nets_or_positions(k, tmp_path):
    areas = np.ones(4)
    fixed = np.zeros(4, bool)
    r = cluster_hypergraph(areas, [0], [], fixed, k, ub_factor=0)
    check_partition(r, areas, fixed, k, ub=0)
    check_fold(r, [0], np.array([], int))
    export_cluster_result(r, tmp_path)
    with np.load(tmp_path / "cluster_graph.npz", allow_pickle=False) as data:
        assert "cluster_positions" not in data


def test_balancing_and_refinement():
    r = cluster_hypergraph(
        [4, 4, 3, 3],
        [0],
        [],
        [False] * 4,
        2,
        ub_factor=0,
        positions=np.zeros((4, 2)),
        algorithm="spatial_topo",
    )
    np.testing.assert_array_equal(r.cluster_areas, [7, 7])
    rng = np.random.default_rng(3)
    pins = rng.integers(500, size=2400)
    ptr = np.arange(0, 2401, 3)
    args = (np.ones(500), ptr, pins, np.zeros(500, bool), 10)
    before = cluster_hypergraph(*args, refine_passes=0)
    after = cluster_hypergraph(*args)
    assert after.metrics["hyperedge_cut"] < before.metrics["hyperedge_cut"]
    assert (
        after.metrics["connectivity_lambda_minus_1"] < before.metrics["connectivity_lambda_minus_1"]
    )
    np.testing.assert_array_equal(after.labels, cluster_hypergraph(*args).labels)


@pytest.mark.parametrize(
    "bad",
    [
        {"node_areas": [1]},
        {"net_ptr": [1]},
        {"net_nodes": [3], "net_ptr": [0, 1]},
        {"num_clusters": 4},
        {"num_clusters": 0},
        {"ub_factor": -1},
        {"node_areas": [0, 1, 1]},
        {"max_net_degree": -1},
        {"refine_passes": -1},
        {"positions": [1, 2]},
        {"algorithm": "kmeans"},
        {"algorithm": "spatial_topo"},
        {"node_areas": [99, 1, 1]},
        {"ub_factor": 0},
    ],
)
def test_invalid_or_infeasible(bad):
    args = {
        "node_areas": [1, 1, 1],
        "net_ptr": [0],
        "net_nodes": [],
        "is_fixed_or_macro": [False] * 3,
        "num_clusters": 2,
    }
    with pytest.raises(ValueError):
        cluster_hypergraph(**(args | bad))


@pytest.fixture(scope="module")
def sample():
    return generate_layout(LayoutGenConfig.preset("mixed_macro_cell", seed=71))


def test_generated_bookshelf_export(sample, tmp_path):
    path = export_bookshelf(sample, tmp_path / "generated")
    g = read_bookshelf_hypergraph(path)
    r = cluster_bookshelf(path, 16)
    check_partition(r, g.node_areas, g.is_fixed_or_macro, 16, g.positions)
    check_fold(r, g.net_ptr, g.net_nodes)
    assert r.metrics["parse_ms"] > 0
    export_cluster_result(r, tmp_path)
    assert json.loads((tmp_path / "cluster_summary.json").read_text()) == r.metrics
    with np.load(tmp_path / "cluster_graph.npz", allow_pickle=False) as data:
        for field, value in vars(r).items():
            if field != "metrics":
                np.testing.assert_array_equal(data[field], value)
    with (tmp_path / "cluster_layout.csv").open() as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["cluster_id", "x", "y", "width", "height", "standard_cell_count"]
    np.testing.assert_allclose(
        np.array(rows[1:], float),
        np.column_stack(
            (np.arange(16), r.cluster_positions, r.cluster_sizes, r.cluster_cell_counts)
        ),
    )


@pytest.mark.parametrize("ext,algorithm", [("npz", "spatial_topo"), ("aux", "hypergraph")])
def test_cli(sample, tmp_path, ext, algorithm):
    out = tmp_path / "out"
    path = (export_npz if ext == "npz" else export_bookshelf)(sample, tmp_path / "input")
    summary = tmp_path / "other" / "stats.json"
    printed = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "data_processor",
            "fast-cluster",
            "--input",
            str(path),
            "--output-dir",
            str(out),
            "--json-out",
            str(summary),
            "--num-clusters",
            "16",
            "--algorithm",
            algorithm,
            "--max-net-degree",
            "20",
            "--ub-factor",
            "12",
            "--device",
            "cpu",
            "--quality-mode",
            "high",
            "--vcycles",
            "2",
        ],
        text=True,
    )
    m = json.loads(printed)
    assert (
        m
        == json.loads(summary.read_text())
        == json.loads((out / "cluster_summary.json").read_text())
    )
    assert m["algorithm"] == algorithm and m["total_multi_pin_nets"] == sample.num_nets
    assert m["device"] == "cpu" and m["quality_mode"] == "high"
    if ext == "npz":
        r = cluster_layout_sample(
            sample,
            16,
            algorithm=algorithm,
            ub_factor=12,
            max_net_degree=20,
            device="cpu",
            quality_mode="high",
            vcycles=2,
        )
        check_partition(
            r,
            sample.sizes.astype(float).prod(1),
            sample.is_macro | sample.is_ports,
            16,
            sample.positions,
            12,
        )
        with np.load(out / "cluster_graph.npz") as data:
            np.testing.assert_array_equal(data["labels"], r.labels)


@pytest.mark.parametrize("flags,expected", [([], True), (["--no-macro-aware"], False)])
def test_cli_macro_aware(aux, tmp_path, flags, expected):
    args = [
        "fast-cluster", "--input", str(aux), "--num-clusters", "2",
        "--ub-factor", "40", "--output-dir", str(tmp_path), *flags,
    ]
    with patch("data_processor.cli.cluster_bookshelf", wraps=cluster_bookshelf) as cluster:
        assert main(args) == 0
    assert cluster.call_args.kwargs["macro_aware"] is expected


@pytest.mark.parametrize("name", ["bad.def", "missing.npz"])
def test_cli_error(name, tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(
            ["fast-cluster", "--input", name, "--num-clusters", "1", "--output-dir", str(tmp_path)]
        )
    assert exc.value.code == 2


def test_fractional_area_no_slack():
    areas = np.full(100_000, 0.1)
    result = cluster_hypergraph(areas, [0], [], np.zeros(len(areas), bool), 10, ub_factor=0)
    np.testing.assert_allclose(result.cluster_areas, 1000, rtol=1e-14)
    np.testing.assert_array_equal(result.cluster_cell_counts, np.full(10, 10_000))


def test_spatial_locality_with_uneven_areas(sample):
    # A few overweight intervals should not trigger global redistribution.
    r = cluster_layout_sample(sample, 64, algorithm="spatial_topo", refine_passes=0)
    fixed = sample.is_macro | sample.is_ports
    check_partition(r, sample.sizes.astype(float).prod(1), fixed, 64, sample.positions)
    cells = sample.positions[~fixed]
    squared_distance = ((cells - r.cluster_positions[r.labels]) ** 2).sum(axis=1)
    assert squared_distance.mean() < 0.1 * cells.var(axis=0).sum()


def test_multilevel_refinement_beats_finest_only():
    from data_processor import fast_cluster as fc

    n, k = 1000, 10
    pins = np.random.default_rng(3).integers(n, size=5400)
    ptr = np.arange(0, 5401, 3)
    args = (np.ones(n), ptr, pins, np.zeros(n, bool), k)
    before = cluster_hypergraph(*args, device="cpu", refine_passes=0)
    graph = fc._incidence(ptr, pins, ~args[3], 50)
    fine = fc._refine(graph, before.labels.copy(), args[0], k, 110, 3, np.random.default_rng(42))
    runs = {}
    for mode in ("fast", "balanced", "high"):
        r = cluster_hypergraph(*args, quality_mode=mode, device="cpu")
        check_partition(r, args[0], args[3], k)
        check_fold(r, ptr, pins)
        assert r.metrics["quality_mode"] == mode and r.metrics["device"] == "cpu"
        runs[mode] = r.metrics["hyperedge_cut"]
    assert runs["balanced"] < np.count_nonzero(np.ptp(fine[pins.reshape(-1, 3)], axis=1))
    assert runs["high"] <= runs["balanced"] < before.metrics["hyperedge_cut"]
    assert (
        runs["high"] == cluster_hypergraph(*args, vcycles=2, device="cpu").metrics["hyperedge_cut"]
    )


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_exact_gains_against_recount(backend):
    # Parallel edges, repeated pins, internal nets and >2 possible targets.
    nets = [
        [0, 1, 2, 3, 4, 5],
        [0, 1, 1],
        [1, 0],
        [2, 3],
        [3, 4, 5],
        [4, 5],
        [2, 2],
        [6, 6, 0, 3],
    ]
    labels = np.array([0, 1, 2, 2, 3, 3, 1])
    ptr = np.r_[0, np.cumsum(list(map(len, nets)))]
    pins = np.concatenate(nets)
    if backend == "numpy":
        from data_processor import fast_cluster as fc

        g = fc._incidence(ptr, pins, np.ones(len(labels), bool), 50)
        gains = fc._gains(g, labels, 4)
    else:
        torch = pytest.importorskip("torch")
        from data_processor import fast_cluster_gpu as gpu

        g = gpu.TensorPartitioner(
            ptr, pins, np.ones(len(labels), bool), np.ones(len(labels)), 4, 3.0, 50, 42, "cpu"
        ).graph
        gains = [x.numpy() for x in gpu._gains(g, torch.from_numpy(labels), 4)]
    assert sorted(g.weights.tolist()) == [1, 1, 1, 1, 1, 2]
    np.testing.assert_array_equal(g.cell_degree, np.bincount(g.net_nodes, minlength=len(labels)))

    def recount(parts):
        degree = np.array([len(set(parts[net])) for net in nets])
        return np.array([(degree > 1).sum(), (degree - 1).sum()])

    expected = {}
    for u in range(len(labels)):
        for t in {labels[v] for net in nets if u in net for v in net} - {labels[u]}:
            moved = labels.copy()
            moved[u] = t
            expected[u, t] = tuple(recount(labels) - recount(moved))
    assert {(u, t): (cut, conn) for u, t, cut, conn in zip(*gains)} == expected


def test_backend_selection_and_validation(monkeypatch, aux):
    for opts in (dict(device="mps"), dict(quality_mode="slow"), dict(vcycles=3)):
        with pytest.raises(ValueError):
            cluster_bookshelf(aux, 2, **opts)
    monkeypatch.setitem(sys.modules, "torch", None)
    for device in ("auto", "cpu"):
        r = cluster_bookshelf(aux, 2, device=device, ub_factor=40, quality_mode="fast")
        assert r.metrics["device"] == "cpu"
        assert r.metrics["std_cell_multi_pin_nets"] == 3
        assert r.metrics["std_cell_hyperedge_cut"] == 1
        assert r.metrics["std_cell_cut_ratio"] == 1 / 3
    with pytest.raises(ValueError, match="CUDA"):
        cluster_bookshelf(aux, 2, device="cuda")


@pytest.mark.parametrize("algorithm", ["hypergraph", "spatial_topo"])
def test_tensor_partition_and_fold(algorithm, monkeypatch):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(31)
    n, k = 504, 10
    pins = rng.integers(n, size=(1500, 4))
    pins[1::11] = pins[::11][: len(pins[1::11]), ::-1]
    ptr = np.arange(0, pins.size + 1, 4)
    fixed = np.arange(n) >= 500
    areas = rng.integers(1, 6, size=n)
    pos = rng.random((n, 2))
    args = (areas, ptr, pins.ravel(), fixed, k)
    backends = [{"_device": "cpu"}]
    if torch.cuda.is_available():
        backends.append({"device": "cuda"})
    for options in backends:
        r = cluster_hypergraph(
            *args, positions=pos, quality_mode="high", algorithm=algorithm, **options
        )
        check_partition(r, areas, fixed, k, pos)
        check_fold(r, ptr, pins.ravel())
        std = [r.labels[net[~fixed[net]]] for net in pins]
        assert r.metrics["std_cell_hyperedge_cut"] == sum(len(set(parts)) > 1 for parts in std)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        cluster_hypergraph(*args, device="cuda")
    assert cluster_hypergraph(*args, device="auto").metrics["device"] == "cpu"


def test_batch_moves_preserve_capacity_and_survivors():
    from data_processor.fast_cluster import _move

    labels = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    area = np.ones(len(labels))
    moved = _move(labels, np.arange(6), np.array([1, 1, 1, 0, 0, 1]), area, 3, 4)
    assert moved == 3
    np.testing.assert_array_equal(np.bincount(labels), [2, 3, 3])


@pytest.fixture(params=["numpy", "torch"])
def partition_backend(request):
    if request.param == "torch":
        pytest.importorskip("torch")
        return {"_device": "cpu"}
    return {"device": "cpu"}


@pytest.mark.parametrize("mode", ["fast", "balanced", "high"])
def test_macro_hubs(partition_backend, mode):
    k, width = 16, 32
    n = k * width
    cells = np.random.default_rng(5).permutation(n)
    nets = np.column_stack((cells, n + np.arange(n) // width))
    fixed = np.arange(n + k) >= n
    areas = np.where(fixed, 1e6, 1.0)
    args = areas, np.arange(n + 1) * 2, nets.ravel(), fixed, k
    opts = dict(partition_backend, quality_mode=mode)
    aware = cluster_hypergraph(*args, **opts)
    blind = cluster_hypergraph(*args, macro_aware=False, **opts)
    for result in (aware, blind):
        check_partition(result, areas, fixed, k)
        adjacency = [len(set(row)) for row in result.labels[cells].reshape(k, width)]
        assert result.metrics["avg_clusters_per_macro"] == np.mean(adjacency)
    assert aware.metrics["avg_clusters_per_macro"] <= 1.5
    assert aware.metrics["avg_clusters_per_macro"] < blind.metrics["avg_clusters_per_macro"] / 4
    # Dropping the preserved pins leaves only isolated standard cells.
    isolated = cluster_hypergraph(np.ones(n), [0], [], np.zeros(n, bool), k, **opts)
    np.testing.assert_array_equal(blind.labels, isolated.labels)
    assert isolated.metrics["avg_clusters_per_macro"] == 0.0


@pytest.mark.parametrize("k", [16, 64])
def test_recursive_community_cuts(partition_backend, k):
    # Shuffled communities with a random endpoint on every tenth net.
    rng = np.random.default_rng(21)
    width = 64
    n = width * k
    ids = rng.permutation(n)
    nets = width * rng.integers(k, size=(3 * n, 1)) + rng.integers(width, size=(3 * n, 3))
    nets[::10, 0] = rng.integers(n, size=len(nets[::10]))
    nets = ids[nets]
    areas, fixed = np.ones(n), np.zeros(n, bool)
    args = areas, np.arange(len(nets) + 1) * 3, nets.ravel(), fixed, k
    direct = cluster_hypergraph(*args, quality_mode="fast", **partition_backend)
    for mode in ("balanced", "high"):
        result = cluster_hypergraph(*args, quality_mode=mode, **partition_backend)
        check_partition(result, areas, fixed, k)
        assert result.cluster_areas.min() >= 0.5 * result.cluster_areas.mean()
        cut = np.count_nonzero(np.ptp(result.labels[nets], axis=1))
        assert cut == result.metrics["std_cell_hyperedge_cut"]
        assert cut < direct.metrics["std_cell_hyperedge_cut"]


@pytest.mark.parametrize("k", [3, 5, 10, 500])
def test_uneven_recursion(partition_backend, k):
    n = 4 * k
    fixed = np.arange(n + 3) >= n
    areas = np.where(fixed, 0.0, 1.0)
    nets = np.column_stack((np.arange(n), np.arange(1, n + 1)))
    r = cluster_hypergraph(
        areas, np.arange(n + 1) * 2, nets.ravel(), fixed, k, ub_factor=0, **partition_backend
    )
    check_partition(r, areas, fixed, k, ub=0)
    assert r.metrics["avg_clusters_per_macro"] == 1 / 3


def test_preserved_mapping_and_original_adjacency(partition_backend):
    # Two macros on a filtered net, a repeated pin and an isolated port.
    fixed = np.array([True, False, True, False, False, True])
    areas = np.array([100, 1, 0, 1, 1, 0])
    args = areas, [0, 2, 7], [0, 1, 0, 1, 2, 3, 3], fixed
    for aware in (True, False):
        result = cluster_hypergraph(
            *args, 3, macro_aware=aware, max_net_degree=2, **partition_backend
        )
        check_partition(result, areas, fixed, 3)
        np.testing.assert_array_equal(result.node_to_clustered_id, [3, 0, 4, 1, 2, 5])
        assert result.metrics["avg_clusters_per_macro"] == 4 / 3
    with pytest.raises(ValueError, match="standard cells"):
        cluster_hypergraph(*args, 4, **partition_backend)


def test_indivisible_cells_zero_slack(partition_backend):
    # Placing the largest three cells in separate bins cannot solve this.
    areas = np.array([6, 5, 5, 4, 4, 3, 3, 1000])
    fixed = np.arange(len(areas)) == 7
    pins = np.array([0, 1, 1, 2, 3, 7, 4, 7, 5, 6])
    ptr = np.arange(0, len(pins) + 1, 2)
    result = cluster_hypergraph(areas, ptr, pins, fixed, 3, ub_factor=0, **partition_backend)
    check_partition(result, areas, fixed, 3, ub=0)
    check_fold(result, ptr, pins)


def test_hubs_cannot_replace_standard_cell_survivors(partition_backend):
    # A hub can move independently but cannot replace a source cell.
    labels = np.array([0, 1, 1, 0, 0])
    area = np.array([1.0, 1.0, 1.0, 0.0, 0.0])
    cells, targets = np.array([0, 3]), np.array([1, 1])
    if "_device" in partition_backend:
        import torch
        from data_processor.fast_cluster_gpu import _move

        parts = torch.from_numpy(labels)
        sizes = torch.from_numpy(area)
        load = torch.tensor([1.0, 2.0], dtype=sizes.dtype)
        moved = _move(parts, sizes, load, 3, torch.from_numpy(cells), torch.from_numpy(targets))
    else:
        from data_processor.fast_cluster import _move

        moved = _move(labels, cells, targets, area, 2, 3)
    assert moved == 1
    np.testing.assert_array_equal(labels, [0, 1, 1, 1, 0])
