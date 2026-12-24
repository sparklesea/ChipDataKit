"""Portable arrays, two-pin Bookshelf and DEF placement interchange."""

import json
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from .config import LayoutGenConfig
from .model import LayoutSample
from .verifier import verify_layout

# Integral DBUs for both decimal pitches and the 1/1024 mixed preset.
DBU_SCALE = 1_024_000


def _path(path, suffix):
    p = Path(path).with_suffix(suffix)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def statistics(sample):
    report = verify_layout(sample)
    return dict(
        num_nodes=sample.num_nodes,
        num_nets=sample.num_nets,
        num_pins=len(sample.pin_owner),
        num_macros=int(sample.is_macro.sum()),
        config=asdict(sample.config),
        is_legal=report.is_legal,
        **asdict(report),
    )


def export_json(sample, path):
    p = _path(path, ".json")
    p.write_text(json.dumps(statistics(sample), indent=2, allow_nan=False) + "\n")
    return p


def export_npz(sample, path, *, event=None):
    p = _path(path, ".npz")
    data = vars(sample).copy()
    data["config"] = json.dumps(asdict(sample.config))
    if event is not None:
        data.update(
            event_type=event.event_type,
            old_to_new_idx=event.old_to_new_idx,
            changed_mask=event.changed_mask,
            pre_hpwl=event.pre_hpwl,
            post_hpwl=event.post_hpwl,
            pre_report=json.dumps(asdict(event.pre_report)),
            post_report=json.dumps(asdict(event.post_report)),
        )
    np.savez(p, **data)
    return p


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {f.name: archive[f.name] for f in fields(LayoutSample)}
    config = json.loads(str(data["config"]))
    # An omitted placement_mode denotes shelf packing.
    config.setdefault("placement_mode", "shelf")
    data["config"] = LayoutGenConfig(**config)
    return LayoutSample(**data)


def export_pyg(sample, path):
    import torch
    from torch_geometric.data import Data

    p = _path(path, ".pt")
    data = Data(
        x=torch.from_numpy(sample.sizes),
        edge_index=torch.from_numpy(sample.edge_index),
        edge_attr=torch.from_numpy(sample.edge_attr),
        is_ports=torch.from_numpy(sample.is_ports),
        is_macro=torch.from_numpy(sample.is_macro),
        metadata=statistics(sample),
    )
    torch.save((torch.from_numpy(sample.positions), data), p)
    return p


def _dbu(sample, scale):
    """Round shared faces once, then derive widths and heights by subtraction."""
    p = (sample.positions.astype(float) + 1) * scale
    half = sample.sizes.astype(float) * (scale / 2)
    lo, hi = np.rint(p - half).astype(int), np.rint(p + half).astype(int)
    if (hi <= lo).any():
        raise ValueError("Increase DBU scale for sub-unit cells")
    return lo, hi - lo


def export_bookshelf(sample, path, scale=DBU_SCALE):
    aux = _path(path, ".aux")
    lo, sizes = _dbu(sample, scale)
    n, e = sample.num_nodes, sample.num_nets
    files = [aux.with_suffix("." + ext) for ext in ("nodes", "nets", "wts", "pl", "scl")]
    nodes, nets, wts, pl, scl = files
    aux.write_text("RowBasedPlacement : " + " ".join(p.name for p in files) + "\n")
    with nodes.open("w") as f:
        f.write(f"UCLA nodes 1.0\n\nNumNodes : {n}\nNumTerminals : {sample.is_ports.sum()}\n")
        for i, (w, h) in enumerate(sizes):
            tag = " terminal" if sample.is_ports[i] else ""
            f.write(f"c{i} {w} {h}{tag}\n")
    with pl.open("w") as f:
        f.write("UCLA pl 1.0\n\n")
        for i, (x, y) in enumerate(lo):
            fixed = " /FIXED" if sample.is_ports[i] else ""
            f.write(f"c{i} {x} {y} : N{fixed}\n")
    with nets.open("w") as f:
        f.write(f"UCLA nets 1.0\n\nNumNets : {e}\nNumPins : {2 * e}\n")
        for j, (a, b) in enumerate(sample.edge_pins.T):
            f.write(f"NetDegree : 2 n{j}\n")
            for pin, direction in ((a, "O"), (b, "I")):
                i = sample.pin_owner[pin]
                offset = sample.pin_offsets[pin].astype(float) * scale
                x, y = np.clip(np.rint(offset), -(sizes[i] // 2), sizes[i] // 2).astype(int)
                f.write(f"  c{i} {direction} : {x} {y}\n")
    wts.write_text("UCLA wts 1.0\n\n" + "".join(f"n{i} 1\n" for i in range(e)))
    # Continuous layouts use nominal routing rows. Snapped designs retain their pitch.
    nominal_rows = 2 ** round(np.log2(np.sqrt(n)))
    height = max(1, round(scale * (sample.config.row_height or 2 / nominal_rows)))
    site = max(1, round(scale * sample.config.site_width))
    rows = 2 * scale // height
    with scl.open("w") as f:
        f.write(f"UCLA scl 1.0\n\nNumRows : {rows}\n")
        for r in range(rows):
            f.write(
                f"CoreRow Horizontal\n  Coordinate : {r * height}\n  Height : {height}\n"
                f"  Sitewidth : {site}\n  Sitespacing : {site}\n  Siteorient : N\n"
                f"  Sitesymmetry : Y\n  SubrowOrigin : 0 NumSites : {2 * scale // site}\nEnd\n"
            )
    return aux


def export_def(sample, path, scale=DBU_SCALE):
    p = _path(path, ".def")
    lo, sizes = _dbu(sample, scale)
    with p.open("w") as f:
        f.write(
            'VERSION 5.8 ;\nDIVIDERCHAR "/" ;\nBUSBITCHARS "[]" ;\nDESIGN synthetic ;\n'
            f"UNITS DISTANCE MICRONS 2000 ;\nDIEAREA ( 0 0 ) ( {2 * scale} {2 * scale} ) ;\n\n"
            f"COMPONENTS {sample.num_nodes} ;\n"
        )
        for i, ((x, y), (w, h)) in enumerate(zip(lo, sizes)):
            master = "MACRO" if sample.is_macro[i] else "CELL"
            status = "FIXED" if sample.is_ports[i] else "PLACED"
            f.write(f"- c{i} {master}_{w}_{h} + {status} ( {x} {y} ) N ;\n")
        f.write(f"END COMPONENTS\n\nPINS 0 ;\nEND PINS\n\nNETS {sample.num_nets} ;\n")
        for j, (a, b) in enumerate(sample.edge_pins.T):
            u, v = sample.pin_owner[[a, b]]
            # Give each two-pin net distinct logical terminals at shared pin sites.
            f.write(f"- n{j} ( c{u} P{a}_{j} ) ( c{v} P{b}_{j} ) ;\n")
        f.write("END NETS\nEND DESIGN\n")
    return p
