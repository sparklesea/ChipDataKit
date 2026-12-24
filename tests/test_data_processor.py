"""Independent numeric checks for the processor and generator interchange."""

import csv
import importlib.util
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from data_processor import corpus_quality as corpus
from data_processor.cell_lib import CellLibrary, load_cell_library
from data_processor.cli import main
from data_processor.corpus_quality import (
    analyze_file,
    count_lines,
    dataset_audit,
    evaluate_diversity,
)
from data_processor.layout_metrics import extract_layout_metrics
from data_processor.netlist2pyg import netlist2pyg, parse_verilog
from layout_generator import LayoutGenConfig, generate_layout, verify_layout
from layout_generator.cli import main as generate
from layout_generator.exporter import DBU_SCALE, export_bookshelf, export_def, export_npz

DATA = Path(__file__).resolve().parents[1] / "examples" / "sample_data"
LIB = DATA / "sky130.csv"
VERILOG = DATA / "example.v"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_library(tmp_path):
    lib = load_cell_library(LIB)
    summary = lib.summary()
    assert len(lib) == summary["cell_count"] == 334
    assert summary["area_max"] > summary["area_mean"] > summary["area_min"] == 0
    assert lib["_const0_"].pin_delays == ()
    assert lib["_const1_"].truth_table == "1"
    assert len(lib["sky130_fd_sc_hd__fa_1"].pin_delays) == 6
    name = "sky130_fd_sc_hd__and2_1"
    assert lib[name].bool_expr == "(A&B)"
    np.testing.assert_allclose(lib.feature_vector(name)[1:], [6.26, 2, 127.82, 133.715, 139.61])
    p = write(
        tmp_path / "lib.csv",
        "cell_name,bool_expr,truth_table,area,pin_delays\n\nz,A,01,1,1,,2,\na,X,10,2\n",
    )
    small = CellLibrary.from_csv(p)
    assert small["a"].type_id == 1 and small["z"].type_id == 2
    assert small["z"].delay_stats == (1, 1.5, 2)
    assert small["a"].delay_stats == (0, 0, 0)


@pytest.mark.parametrize("row", ["a,b", "a,b,10,nan", "a,b,10,3\na,c,00,4"])
def test_bad_library(tmp_path, row):
    with pytest.raises(ValueError):
        load_cell_library(write(tmp_path / "bad.csv", row))


def test_graph_and_anonymization(tmp_path):
    lib = load_cell_library(LIB)
    graph = netlist2pyg(VERILOG, lib)
    assert (graph.num_nodes, graph.num_edges) == (7, 6)
    assert graph.node_names == ["a", "b", "c", "U1", "U2", "U3", "y"]
    np.testing.assert_array_equal(graph.edge_index, [[0, 1, 2, 3, 4, 5], [3, 3, 4, 5, 5, 6]])
    assert graph.x[:, 4].sum() == 3 and graph.x[:, 5].sum() == 1
    np.testing.assert_allclose(graph.x[3, 1:], [6.26, 2, 1, 0, 0, 127.82, 133.715, 139.61])
    assert [graph.pin_names[i] for i in graph.edge_attr[4]] == ["Y", "B"]
    hidden = tmp_path / "out" / "anon.v"
    anon = netlist2pyg(VERILOG, LIB, tmp_path / "graph.npz", anonymize=True, anonymized_v=hidden)
    text = hidden.read_text()
    assert not re.search(r"\b(example|U[123]|w[12]|a|b|c|y)\b", text)
    assert all(tag in text for tag in ("mod_0", "inst_0", "net_0", "port_0"))
    assert text == parse_verilog(VERILOG).anonymized().verilog()
    roundtrip = netlist2pyg(hidden, lib, tmp_path / "stats.json")
    for g in (anon, roundtrip):
        np.testing.assert_array_equal(g.x, graph.x)
        np.testing.assert_array_equal(g.edge_index, graph.edge_index)
        np.testing.assert_array_equal(g.edge_attr, graph.edge_attr)
    assert json.loads((tmp_path / "stats.json").read_text())["num_edges"] == 6
    with np.load(tmp_path / "graph.npz", allow_pickle=False) as z:
        assert z["node_names"].tolist() == anon.node_names
        assert z["edge_nets"].tolist() == anon.edge_nets
        assert str(z["module"]) == "mod_0"
        np.testing.assert_array_equal(z["edge_index"], graph.edge_index)
    assert netlist2pyg(VERILOG, lib, include_outputs=False).num_edges == 5
    with pytest.raises(ValueError):
        anon.save(tmp_path / "bad.bin")


def test_bus_constants_and_aliases(tmp_path):
    p = write(
        tmp_path / "bus.v",
        """
    module demo(data, result, pin);
    input [7:0] data;
    output [0:1] result;
    inout pin;
    wire tmp;
    assign result = {tmp, data[2]};
    (* keep = 1 *) AND2 priv(.A(data[7]), .B(1'b1), .Y(tmp), .UNUSED());
    endmodule
    """,
    )
    g = netlist2pyg(p, LIB)
    edges = {(g.node_names[a], g.node_names[b]) for a, b in g.edge_index.T}
    assert edges == {
        ("data[7]", "priv"),
        ("1'b1", "priv"),
        ("priv", "result[0]"),
        ("data[2]", "result[1]"),
        ("pin", "pin:out"),
    }
    assert "_const1_" in g.cell_types
    out = tmp_path / "bus_anon.v"
    netlist2pyg(p, LIB, anonymized_v=out)
    assert "data" not in out.read_text()
    np.testing.assert_array_equal(netlist2pyg(out, LIB).edge_index, g.edge_index)
    empty = netlist2pyg(write(p, "module top(); endmodule"), LIB)
    assert (
        empty.x.shape == (0, 9)
        and empty.edge_index.shape == (2, 0)
        and empty.edge_attr.shape == (0, 2)
    )


@pytest.mark.parametrize(
    "text",
    [
        "bad",
        "module m(a); endmodule",
        "module m(input ?); endmodule",
        "module m; bad; endmodule",
        "module m; foo bar(x); endmodule",
        "module m(output a); assign a = ~b; endmodule",
        "module m(output a); assign a=b; assign b=a; endmodule",
    ],
)
def test_invalid_netlist(tmp_path, text):
    with pytest.raises(ValueError):
        netlist2pyg(write(tmp_path / "bad.v", text), LIB)


def test_optional_pt_contract(monkeypatch, tmp_path):
    path = tmp_path / "graph.pt"
    with monkeypatch.context() as blocked:
        blocked.setitem(sys.modules, "torch", None)
        graph = netlist2pyg(VERILOG, LIB, tmp_path / "plain.npz")
        with pytest.raises(ImportError):
            graph.save(path)
    if all(importlib.util.find_spec(name) for name in ("torch", "torch_geometric")):
        import torch

        graph.save(path)
        restored = torch.load(path, weights_only=False)
        assert restored.validate()
        np.testing.assert_array_equal(restored.edge_index.numpy(), graph.edge_index)
        np.testing.assert_array_equal(restored.x.numpy(), graph.x)
        return
    saved = {}
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            from_numpy=np.asarray, save=lambda data, output: saved.update({output: data})
        ),
    )
    monkeypatch.setitem(sys.modules, "torch_geometric.data", SimpleNamespace(Data=SimpleNamespace))
    graph.save(path)
    assert saved[path].edge_index.shape == (2, 6)
    assert saved[path].metadata["module"] == "example"


@pytest.mark.parametrize(
    "idx,units,length,width,height,nets",
    [(0, 2000, 8000, 5, 5, 1), (1, 1000, 11972, 139.944, 140, 2)],
)
def test_sample_metrics(idx, units, length, width, height, nets):
    r = extract_layout_metrics(DATA / f"example_{idx}.def")
    assert r.component_count == 2 and r.pin_count == idx
    assert r.dbu_per_um == units and r.total_wirelength_dbu == length
    assert r.routed_net_count == r.total_net_count == nets
    assert r.total_wirelength_um == pytest.approx(length / units)
    assert r.core_width_um == width and r.core_height_um == height
    assert r.die_area_um2 == pytest.approx(width * height)
    assert r.congestion_grid.shape == (32, 32)
    assert r.max_bin_wire_density > r.avg_bin_wire_density > 0
    assert r.avg_bin_wire_density == pytest.approx(r.wirelength_density)
    assert r.congestion_ratio == pytest.approx(r.congestion_grid.max() / r.congestion_grid.mean())
    assert r.is_legal is None
    assert json.loads(r.to_json())["total_wirelength_dbu"] == length
    assert "Total wirelength" in r.to_text()


def test_polygon_partial_routes_and_pins(tmp_path):
    path = write(
        tmp_path / "mixed.def",
        """
    UNITS DISTANCE MICRONS 10 ;
    DIEAREA ( -10 0 ) ( 90 0 ) ( 90 20 ) ( 10 20 ) ( 10 100 ) ( -10 100 ) ;
    COMPONENTS 2 ;
    - u CELL_10_20 + PLACED ( -10 0 ) E ;
    - v inv + UNPLACED ;
    END COMPONENTS
    PINS 1 ;
    - p + NET b + FIXED ( 10 90 ) N ;
    END PINS
    NETS 3 ;
    - a + ROUTED M1 ( -10 0 ) ( * 10 ) NEW M2 ( 50 10 ) ( 60 * 2 ) ;
    - b ( PIN p ) ( u A ) ;
    - c ( v A ) ( PIN p ) ;
    END NETS
    """,
    )
    r = extract_layout_metrics(path, 5)
    assert (r.routed_net_count, r.hpwl_net_count, r.unresolved_net_count) == (1, 1, 1)
    assert r.die_area_dbu2 == 3600 and r.die_area_basis == "polygon"
    assert r.total_wirelength_dbu == 20 + 10 + 85
    assert r.congestion_grid.sum() * 4 == pytest.approx(11.5)


@pytest.mark.parametrize("preset", ["small_v1", "mixed_macro_cell"])
def test_layout_roundtrip(tmp_path, preset):
    s = generate_layout(LayoutGenConfig.preset(preset, seed=71))
    ref = verify_layout(s)
    de = extract_layout_metrics(export_def(s, tmp_path / "cad"))
    bs = extract_layout_metrics(export_bookshelf(s, tmp_path / "cad"))
    for r in (de, bs):
        assert r.component_count == s.num_nodes
        assert r.total_net_count == r.hpwl_net_count == s.num_nets
        assert r.routed_net_count == r.unresolved_net_count == 0
        assert r.is_legal and r.overlap_pair_count == r.pin_out_of_cell_count == 0
        assert r.density == pytest.approx(ref.actual_density, abs=1e-5)
        assert r.die_area_dbu2 == (2 * DBU_SCALE) ** 2
        assert r.total_wirelength_dbu > 0
        assert r.avg_bin_wire_density == pytest.approx(r.wirelength_density)
    a, b = s.edge_index[:, : s.num_nets]
    center_length = abs(s.positions[a].astype(float) - s.positions[b]).sum()
    assert de.total_wirelength_dbu == pytest.approx(center_length * DBU_SCALE, abs=2 * s.num_nets)
    assert bs.total_wirelength_dbu == pytest.approx(ref.hpwl * DBU_SCALE, abs=4 * s.num_nets)


def test_bookshelf_overlap(tmp_path):
    write(tmp_path / "p.nodes", "a 2 4\nb 2 2\n")
    write(tmp_path / "p.pl", "a 0 0 : E /FIXED\nb 1 0 : N\n")
    path = write(tmp_path / "p.nets", "NetDegree : 2 n0\na O : 0 1\nb I\n")
    r = extract_layout_metrics(path, dbu_per_um=1)
    assert r.overlap_pair_count == 1 and not r.is_legal
    assert r.total_wirelength_dbu == 1
    assert r.die_area_dbu2 == 8
    for bad in ("bad", "NetDegree : 2 n0\na O\n"):
        with pytest.raises(ValueError):
            extract_layout_metrics(write(path, bad))
    write(tmp_path / "p.pl", "b 1 0 : N")
    with pytest.raises(ValueError):
        extract_layout_metrics(path)


def test_invalid_geometry(tmp_path):
    for path in (VERILOG, write(tmp_path / "bad.def", "")):
        with pytest.raises(ValueError):
            extract_layout_metrics(path)
    with pytest.raises(ValueError):
        extract_layout_metrics(DATA / "example_0.def", 0)


def test_streaming(tmp_path, monkeypatch):
    p = write(
        tmp_path / "cpu_01.v",
        "module a(input wire [7:0] a,b, output reg c);\n"
        '/* reg d; */ wire x, y; // module\n reg signed [2:0] z; initial $display("wire; \\"reg");\nendmodule',
    )
    for size in range(1, 32):
        monkeypatch.setattr(corpus, "CHUNK", size)
        row = analyze_file(p)
        assert count_lines(p) == row["line_count"] == 4
        assert row["size_bytes"] == p.stat().st_size
        assert row["avg_line_length"] == p.stat().st_size / 4
        assert row["module_count"] == 1 and row["port_count"] == 3
        assert row["wire_count"] == 2 and row["reg_count"] == 1
        assert len(row["keywords"]) == 15 and row["keywords"]["reg"] == 2
    monkeypatch.setattr(corpus, "CHUNK", 8192)
    p.write_bytes(b"module " + b"x" * 3000000 + b";\nendmodule\n")
    assert analyze_file(p)["module_count"] == 1 and count_lines(p) == 2
    assert count_lines(write(p, "")) == 0


def test_diversity(tmp_path):
    assert evaluate_diversity(tmp_path)["overall_diversity_score"] == 0
    write(tmp_path / "github" / "cpu_a.v", "module a(input x); wire y; assign y=x; endmodule\n")
    write(
        tmp_path / "opencores" / "cpu_b.sv",
        "module b(input x, output y);\nreg z; always if (x) z=1;\nendmodule",
    )
    write(tmp_path / "other.v", "// empty\n")
    csv_out, summary = tmp_path / "data.csv", tmp_path / "stats.json"
    stats = evaluate_diversity(tmp_path, csv_out, summary)
    assert json.loads(summary.read_text()) == stats
    dims = stats["dimensions"]
    assert len(dims) == 5 and stats["total_files"] == 3
    assert stats["overall_diversity_score"] == pytest.approx(
        np.mean([d["score"] for d in dims.values()])
    )
    assert 0 < stats["overall_diversity_score"] < 1
    assert dims["source_distribution"]["score"] == pytest.approx(1)
    assert dims["size_diversity"]["line_count_cv"] == pytest.approx(
        np.std([1, 3, 1]) / np.mean([1, 3, 1])
    )
    assert dims["intra_family_diversity"]["families"]["cpu"]["jaccard_distance"] == pytest.approx(
        1 - 2 / 8
    )
    assert dims["syntactic_diversity"]["keyword_totals"]["module"] == 2
    with csv_out.open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 3 and rows[0]["assign"] == "1"


def test_static_batch(tmp_path):
    generate(
        [
            "generate",
            "--num-samples",
            "3",
            "--num-nodes",
            "32",
            "--output",
            str(tmp_path),
            "--formats",
            "def",
            "bookshelf",
            "npz",
        ]
    )
    first = tmp_path / "layout_00000"
    first.with_suffix(".npz").unlink()
    first.with_suffix(".def").unlink()
    for ext in (".npz", ".nodes", ".aux"):
        (tmp_path / "layout_00001").with_suffix(ext).unlink()
    report = dataset_audit(tmp_path, tmp_path / "report.json")
    assert report == json.loads((tmp_path / "report.json").read_text())
    assert report["total_logic_nodes"] == 96 and report["total_samples"] == 3
    assert (
        report["node_mean"]
        == report["node_median"]
        == report["node_max"]
        == report["node_p95"]
        == 32
    )
    assert report["node_std"] == report["failed_parse_count"] == 0
    assert report["all_legal"] and report["all_unique"]
    assert report["legality_percent"] == report["uniqueness_percent"] == 100


def test_dynamic_batch(tmp_path):
    for seed in (11, 17):
        generate(
            [
                "generate-eco",
                "--num-nodes",
                "32",
                "--seed",
                str(seed),
                "--output",
                str(tmp_path / str(seed)),
            ]
        )
    audit = dataset_audit(tmp_path)
    assert audit["total_samples"] == 12 and audit["eco_event_count"] == 10
    assert audit["total_logic_nodes"] == 2 * (32 * 6 + 1)
    assert audit["node_p95"] == 33 and audit["node_median"] == 32
    assert audit["sequence_count"] == audit["unique_sequence_count"] == 2
    assert audit["failed_parse_count"] == 0 and audit["all_legal"] and audit["all_unique"]
    for seed in (11, 17):
        p = tmp_path / str(seed) / "events.json"
        data = json.loads(p.read_text())
        if seed == 11:
            data["config"]["num_events"] = 6
        else:
            data["events"][0]["event_type"] = "delete"
        p.write_text(json.dumps(data))
    assert dataset_audit(tmp_path)["failed_parse_count"] == 2


def test_audit_failures_and_duplicates(tmp_path):
    assert not dataset_audit(tmp_path)["all_legal"]
    s = generate_layout(LayoutGenConfig(num_nodes=20))
    export_npz(s, tmp_path / "sample")
    export_npz(s, tmp_path / "copy")
    s.positions[0] = s.positions[1]
    export_npz(s, tmp_path / "overlap")
    write(tmp_path / "broken.npz", "invalid")
    write(tmp_path / "bad.def", "bad")
    s.config.num_nodes = 21
    export_npz(s, tmp_path / "mismatch")
    audit = dataset_audit(tmp_path)
    assert audit["duplicate_count"] == 1 and audit["failed_parse_count"] == 3
    assert audit["duplicate_of"] == {"sample": "copy"}
    assert audit["legal_samples"] == 2 and audit["parsed_samples"] == 3
    assert not audit["all_legal"] and not audit["all_unique"]
    assert dataset_audit(DATA)["unknown_legality_count"] == 2


def test_audit_bad_metadata(tmp_path):
    generate(["generate-eco", "--num-nodes", "32", "--num-events", "1", "--output", str(tmp_path)])
    path = next(tmp_path.glob("eco*.npz"))
    with np.load(path) as data:
        arrays = dict(data)
    np.savez(path, **(arrays | dict(old_to_new_idx=np.zeros(32))))
    export_def(generate_layout(), tmp_path / "base")
    report = dataset_audit(tmp_path)
    assert report["failed_parse_count"] == 3
    assert "Invalid ECO mapping" in report["failures"][path.stem]
    assert "Companion" in report["failures"]["base"]


def test_cli(tmp_path, capsys, monkeypatch):
    with pytest.raises(SystemExit) as help_exit:
        main(["--help"])
    assert help_exit.value.code == 0
    assert "cdk-proc " in capsys.readouterr().out
    anon = tmp_path / "demo.v"
    args = [
        "netlist2pyg",
        "--input",
        str(VERILOG),
        "--cell-lib",
        str(LIB),
        "--output",
        str(tmp_path / "graph.npz"),
        "--anonymize",
        "--anonymized-v",
        str(anon),
    ]
    monkeypatch.setattr(sys, "argv", ["cdk-proc", *args])
    with pytest.raises(SystemExit) as result:
        runpy.run_module("data_processor", run_name="__main__")
    assert result.value.code == 0 and json.loads(capsys.readouterr().out)["num_nodes"] == 7
    assert "mod_0" in anon.read_text()
    metrics = ["extract-metrics", "--input", str(DATA / "example_0.def"), "--grid-size", "4"]
    assert main(metrics) == 0
    assert "Congestion (4x4)" in capsys.readouterr().out
    path = tmp_path / "out" / "stats.json"
    assert main(metrics + ["--format", "json", "--output", str(path)]) == 0
    assert len(json.loads(path.read_text())["congestion_grid"]) == 4
    assert (
        main(
            [
                "eval-diversity",
                "--input-dir",
                str(tmp_path),
                "--csv-out",
                str(tmp_path / "out.csv"),
                "--json-out",
                str(path),
            ]
        )
        == 0
    )
    assert json.loads(path.read_text())["total_files"] == 1
    export_npz(generate_layout(), tmp_path / "batch" / "layout")
    assert (
        main(["audit-dataset", "--input-dir", str(tmp_path / "batch"), "--json-out", str(path)])
        == 0
    )
    assert json.loads(path.read_text())["all_legal"]
    out = subprocess.check_output([sys.executable, "-m", "data_processor", *metrics], text=True)
    assert "8000 DBU" in out


def test_invalid_dataset_paths_and_graph(tmp_path):
    for command in (dataset_audit, evaluate_diversity):
        with pytest.raises(NotADirectoryError):
            command(tmp_path / "absent")
    s = generate_layout()
    s.edge_pins[0, 0] = -1
    export_npz(s, tmp_path / "bad")
    assert dataset_audit(tmp_path)["failures"] == {"bad": "Inconsistent graph connectivity"}


def test_malformed_geometry(tmp_path):
    text = (DATA / "example_0.def").read_text().replace("metal1 ( 1000", "metal1 ( *")
    with pytest.raises(ValueError, match="initial route"):
        extract_layout_metrics(write(tmp_path / "bad.def", text))
    path = export_bookshelf(generate_layout(), tmp_path / "bad_rows")
    write(path.with_suffix(".scl"), "SubrowOrigin : 0 NumSites : 300")
    with pytest.raises(ValueError, match="row geometry"):
        extract_layout_metrics(path)


def test_power_pins_and_import(tmp_path):
    assert runpy.run_module("data_processor.__main__")["main"] is main
    p = write(
        tmp_path / "power.v",
        "module m(input a, input v, output y); "
        "sky130_fd_sc_hd__inv_1 g(.A(a), .VPWR(v), .Y(y)); endmodule",
    )
    g = netlist2pyg(p, LIB)
    assert g.edge_nets == ["a", "y"]


def test_repeated_snapshot_in_unique_sequence(tmp_path):
    generate(["generate-eco", "--num-nodes", "32", "--seed", "135", "--output", str(tmp_path)])
    report = dataset_audit(tmp_path)
    assert report["sequence_uniqueness_percent"] == report["sequence_legality_percent"] == 100
    assert report["duplicate_of"] == {"eco_00001_delete": "base"}
    assert report["uniqueness_percent"] == pytest.approx(500 / 6)
