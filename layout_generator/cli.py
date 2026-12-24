"""Batch generation, ECO traces, verification and CPU timing."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from . import generate_layout
from .config import EVENTS, PLACEMENT_MODES, PRESETS, EcoConfig, LayoutGenConfig
from .dynamic_eco import generate_eco_sequence
from .exporter import (
    export_bookshelf,
    export_def,
    export_json,
    export_npz,
    export_pyg,
    load_npz,
    statistics,
)
from .visualizer import visualize

EXPORT = {
    "npz": export_npz,
    "json": export_json,
    "def": export_def,
    "bookshelf": export_bookshelf,
    "pt": export_pyg,
    "pyg": export_pyg,
    "png": visualize,
}


def _worker(job):
    cfg, base, formats = job
    sample = generate_layout(cfg)
    for fmt in formats:
        func = EXPORT[fmt]
        func(sample, base.with_suffix(".png") if fmt == "png" else base)
    return str(base)


def _positive(value):
    x = int(value)
    if x < 1:
        raise argparse.ArgumentTypeError("Expected a positive count")
    return x


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cdk-gen")
    commands = parser.add_subparsers(required=True, dest="command")
    check = commands.add_parser("verify")
    check.add_argument("path", type=Path)
    for name in ("generate", "generate-eco", "benchmark"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--preset", choices=PRESETS, default="small_v1")
        cmd.add_argument("--config", type=Path)
        cmd.add_argument("--num-nodes", type=_positive)
        cmd.add_argument("--target-density", type=float)
        cmd.add_argument("--placement-mode", choices=PLACEMENT_MODES)
        cmd.add_argument("--seed", type=int)
        if name != "benchmark":
            cmd.add_argument(
                "--output", "--out", "--output-dir", type=Path, default=Path("layouts")
            )
        if name != "generate-eco":
            cmd.add_argument("--num-samples", type=_positive, default=1)
        if name == "generate":
            cmd.add_argument("--formats", nargs="+", default=["npz"])
            cmd.add_argument("--workers", type=_positive, default=1)
        elif name == "generate-eco":
            cmd.add_argument("--input", type=Path)
            cmd.add_argument("--num-events", type=_positive, default=5)
            cmd.add_argument("--events", choices=EVENTS, nargs="+", default=EVENTS)
            cmd.add_argument("--independent", action="store_true")
            cmd.add_argument("--png", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "verify":
        report = statistics(load_npz(args.path))
        print(json.dumps(report, indent=2))
        return int(not report["is_legal"])
    cfg = (
        LayoutGenConfig.from_yaml(args.config)
        if args.config
        else LayoutGenConfig.preset(args.preset)
    )
    cfg = replace(
        cfg,
        **{
            k: getattr(args, k)
            for k in ("num_nodes", "target_density", "placement_mode", "seed")
            if getattr(args, k) is not None
        },
    )
    if args.command == "generate-eco":
        sample = load_npz(args.input) if args.input else generate_layout(cfg)
        eco = EcoConfig(args.num_events, tuple(args.events), not args.independent, cfg.seed)
        export_npz(sample, args.output / "base")
        manifest = []
        for i, event in enumerate(generate_eco_sequence(sample, eco)):
            base = args.output / f"eco_{i:05d}_{event.event_type}"
            path = export_npz(event.post, base, event=event)
            if args.png:
                visualize(event.post, base.with_suffix(".png"), event=event)
            manifest.append(
                {
                    "path": path.name,
                    "event_type": event.event_type,
                    "pre_report": asdict(event.pre_report),
                    "post_report": asdict(event.post_report),
                }
            )
        (args.output / "events.json").write_text(
            json.dumps({"config": asdict(eco), "events": manifest}, indent=2) + "\n"
        )
    elif args.command == "benchmark":
        times = []
        for i in range(args.num_samples):
            start = time.perf_counter()
            sample = generate_layout(replace(cfg, seed=cfg.seed + i))
            times.append(time.perf_counter() - start)
        print(
            json.dumps(
                {
                    "seconds": times,
                    "mean_seconds": sum(times) / len(times),
                    "last": statistics(sample),
                },
                indent=2,
            )
        )
    else:
        formats = [s for arg in args.formats for s in arg.split(",")]
        if set(formats) - EXPORT.keys():
            parser.error(f"Choose formats from {list(EXPORT)}")
        jobs = [
            (replace(cfg, seed=cfg.seed + i), args.output / f"layout_{i:05d}", formats)
            for i in range(args.num_samples)
        ]
        if args.workers == 1:
            for job in jobs:
                print(_worker(job))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for base in pool.map(_worker, jobs):
                    print(base)
    return 0
