"""Command-line entry point for EDA data processing."""

import argparse
import json
from pathlib import Path

from .corpus_quality import dataset_audit, evaluate_diversity
from .fast_cluster import cluster_bookshelf, cluster_layout_sample, export_cluster_result
from .layout_metrics import extract_layout_metrics
from .netlist2pyg import netlist2pyg


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cdk-proc")
    commands = parser.add_subparsers(required=True, dest="command")
    net = commands.add_parser("netlist2pyg")
    net.add_argument("--input", required=True)
    net.add_argument("--cell-lib", required=True)
    net.add_argument("--output", required=True, help="Graph .npz, .pt or summary .json")
    net.add_argument("--anonymize", action="store_true")
    net.add_argument("--anonymized-v")
    metrics = commands.add_parser("extract-metrics")
    metrics.add_argument("--input", required=True)
    metrics.add_argument("--format", choices=("text", "json"), default="text")
    metrics.add_argument("--output", type=Path)
    metrics.add_argument("--grid-size", type=int, default=32)
    cluster = commands.add_parser("fast-cluster", help="Cluster movable standard cells")
    cluster.add_argument("--input", required=True, type=Path)
    cluster.add_argument("--num-clusters", required=True, type=int)
    cluster.add_argument(
        "--algorithm", choices=("hypergraph", "spatial_topo"), default="hypergraph"
    )
    cluster.add_argument("--max-net-degree", type=int, default=50)
    cluster.add_argument("--ub-factor", type=float, default=10.0)
    cluster.add_argument("--refine-passes", type=int, default=3)
    cluster.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cluster.add_argument("--quality-mode", choices=("fast", "balanced", "high"), default="balanced")
    cluster.add_argument("--vcycles", choices=(1, 2), type=int)
    cluster.add_argument("--seed", type=int, default=42)
    cluster.add_argument("--macro-height-factor", type=float, default=2.0, help="Bookshelf only")
    cluster.add_argument(
        "--no-macro-aware",
        action="store_false",
        dest="macro_aware",
        help="Disable zero-area macro hub awareness during hypergraph clustering",
    )
    cluster.add_argument("--output-dir", required=True, type=Path)
    cluster.add_argument("--json-out", type=Path)
    for name in ("eval-diversity", "audit-dataset"):
        sub = commands.add_parser(name)
        sub.add_argument("--input-dir", required=True)
        sub.add_argument("--json-out")
        if name == "eval-diversity":
            sub.add_argument("--csv-out")
    args = parser.parse_args(argv)
    if args.command == "fast-cluster":
        options = {
            "algorithm": args.algorithm,
            "device": args.device,
            "quality_mode": args.quality_mode,
            "vcycles": args.vcycles,
            "max_net_degree": args.max_net_degree,
            "ub_factor": args.ub_factor,
            "refine_passes": args.refine_passes,
            "seed": args.seed,
            "macro_aware": args.macro_aware,
        }
        try:
            if args.input.suffix.lower() == ".aux":
                partition = cluster_bookshelf(
                    args.input,
                    args.num_clusters,
                    macro_height_factor=args.macro_height_factor,
                    **options,
                )
            elif args.input.suffix.lower() == ".npz":
                partition = cluster_layout_sample(args.input, args.num_clusters, **options)
            else:
                cluster.error("--input must be a Bookshelf .aux or layout_generator .npz")
        except (OSError, ValueError, KeyError) as exc:
            cluster.error(str(exc))
        export_cluster_result(partition, args.output_dir)
        result = partition.metrics
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    elif args.command == "netlist2pyg":
        graph = netlist2pyg(
            args.input,
            args.cell_lib,
            args.output,
            anonymize=args.anonymize,
            anonymized_v=args.anonymized_v,
        )
        result = graph.summary()
    elif args.command == "extract-metrics":
        report = extract_layout_metrics(args.input, args.grid_size)
        text = report.to_json() if args.format == "json" else report.to_text()
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n")
        else:
            print(text)
        return 0
    elif args.command == "eval-diversity":
        result = evaluate_diversity(args.input_dir, args.csv_out, args.json_out)
    else:
        result = dataset_audit(args.input_dir, args.json_out)
    print(json.dumps(result, indent=2))
    return 0
