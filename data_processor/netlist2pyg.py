"""Flat gate-level Verilog with named pins, numeric ranges and direct assigns."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cell_lib import CellLibrary, load_cell_library

IDENT = r"(?:[a-zA-Z_$][\w$]*|\\[^\s]+)"
DECL = r"(input|output|inout|wire)"
OUTPUTS = {
    "X",
    "Y",
    "Z",
    "ZN",
    "Q",
    "QN",
    "QB",
    "O",
    "O1",
    "OUT",
    "F",
    "S",
    "SUM",
    "CO",
    "COUT",
    "GCLK",
    "CLKOUT",
    "HI",
    "LO",
}
_EDGE_FEATURES = ("driver_pin_id", "sink_pin_id")
FEATURES = (
    "type_id",
    "area",
    "fanin",
    "fanout",
    "is_pi",
    "is_po",
    "delay_min",
    "delay_mean",
    "delay_max",
)


def _range(left, right):
    a, b = int(left), int(right)
    step = 1 if b >= a else -1
    return range(a, b + step, step)


@dataclass
class Netlist:
    module: str
    ports: dict
    widths: dict
    instances: dict
    assigns: list

    def bits(self, signal):
        if not signal:
            return []
        if signal.startswith("{") and signal.endswith("}"):
            return [b for part in signal[1:-1].split(",") for b in self.bits(part.strip())]
        literal = re.fullmatch(r"(?:(\d+)'[bB])?([01]+)", signal)
        if literal:
            digits = literal[2]
            width = int(literal[1] or len(digits))
            return [f"1'b{v}" for v in digits.zfill(width)[-width:]]
        m = re.fullmatch(rf"({IDENT})\s*(?:\[\s*(\d+)\s*(?::\s*(\d+)\s*)?\])?", signal)
        if not m:
            raise ValueError(f"Unsupported signal expression: {signal}")
        name, left, right = m.groups()
        width = self.widths.setdefault(name, None)
        if left is not None:
            width = (left, right or left)
        return [f"{name}[{i}]" for i in _range(*width)] if width else [name]

    def anonymized(self):
        ports = {key: f"port_{i}" for i, key in enumerate(self.ports)}
        wires = (k for k in self.widths if k not in ports)
        mapping = ports | {key: f"net_{i}" for i, key in enumerate(wires)}

        def rename(expr):
            return re.sub(rf"\d+'[bB][01]+|{IDENT}", lambda m: mapping.get(m[0], m[0]), expr)

        instances = {
            f"inst_{i}": (cell, [(pin, rename(net)) for pin, net in pins])
            for i, (cell, pins) in enumerate(self.instances.values())
        }
        return Netlist(
            "mod_0",
            {ports[k]: d for k, d in self.ports.items()},
            {mapping[k]: w for k, w in self.widths.items()},
            instances,
            [(rename(a), rename(b)) for a, b in self.assigns],
        )

    def verilog(self):
        lines = [f"module {self.module} ({', '.join(self.ports)});"]
        for name, width in self.widths.items():
            decl = self.ports.get(name, "wire")
            span = f"[{width[0]}:{width[1]}] " if width else ""
            lines.append(f"  {decl} {span}{name};")
        for lhs, rhs in self.assigns:
            lines.append(f"  assign {lhs} = {rhs};")
        for name, (cell, pins) in self.instances.items():
            args = ", ".join(f".{pin}({net})" for pin, net in pins)
            lines.append(f"  {cell} {name} ({args});")
        return "\n".join([*lines, "endmodule", ""])


def parse_verilog(path):
    text = re.sub(
        r"//[^\n]*|/\*.*?\*/|\(\*.*?\*\)|^\s*`[^\n]*",
        " ",
        Path(path).read_text(),
        flags=re.S | re.M,
    )
    m = re.fullmatch(rf"\s*module\s+({IDENT})\s*(?:\((.*?)\))?\s*;(.*?)endmodule\s*", text, re.S)
    if not m:
        raise ValueError("Expected one flat Verilog module")
    design = Netlist(m[1], {}, {}, {}, [])

    def declarations(items):
        direction = width = None
        for item in items.split(","):
            if not item.strip():
                continue
            match = re.fullmatch(
                rf"\s*(?:{DECL}\s+)?(?:(?:wire|reg|logic|signed|unsigned)\s+)*"
                rf"(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*)?({IDENT})\s*",
                item,
            )
            if not match:
                raise ValueError(f"Unsupported declaration: {item}")
            kind, left, right, name = match.groups()
            if kind:
                direction, width = kind, None
            if left:
                width = (left, right)
            if direction != "wire":
                design.ports[name] = direction
            design.widths[name] = width or design.widths.get(name)

    declarations(m[2] or "")
    for statement in m[3].split(";"):
        s = statement.strip()
        if not s:
            continue
        if re.match(DECL + r"\b", s):
            declarations(s)
        elif re.match(r"assign\s", s):
            a, b = map(str.strip, s[7:].split("=", 1))
            design.assigns.append((a, b))
            design.bits(a)
            design.bits(b)
        else:
            inst = re.fullmatch(rf"({IDENT})\s+({IDENT})\s*\((.*)\)", s, re.S)
            if not inst or inst[2] in design.instances:
                raise ValueError(f"Unsupported or duplicate instance: {s}")
            pins = []
            for field in re.split(r",\s*(?=\.)", inst[3]):
                p = re.fullmatch(rf"\s*\.({IDENT})\s*\(([^()]*)\)\s*", field)
                if not p:
                    raise ValueError(f"Expected named pin: {field}")
                net = p[2].strip()
                design.bits(net)
                pins.append((p[1], net))
            design.instances[inst[2]] = inst[1], pins
    if None in design.ports.values():
        raise ValueError("Missing port direction")
    return design


@dataclass
class Graph:
    module: str
    node_names: list
    cell_types: list
    x: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    pin_names: list
    edge_nets: list

    @property
    def num_nodes(self):
        return len(self.node_names)

    @property
    def num_edges(self):
        return len(self.edge_nets)

    def summary(self):
        return dict(
            module=self.module,
            num_nodes=self.num_nodes,
            num_edges=self.num_edges,
            num_pi=int(self.x[:, 4].sum()),
            num_po=int(self.x[:, 5].sum()),
            node_features=FEATURES,
            edge_features=_EDGE_FEATURES,
            pin_names=self.pin_names,
            cell_types=sorted(set(self.cell_types)),
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".pt":
            import torch
            from torch_geometric.data import Data

            data = Data(
                x=torch.from_numpy(self.x),
                edge_index=torch.from_numpy(self.edge_index),
                edge_attr=torch.from_numpy(self.edge_attr),
                metadata=self.summary(),
                node_names=self.node_names,
                edge_nets=self.edge_nets,
                cell_types=self.cell_types,
            )
            torch.save(data, path)
        elif path.suffix == ".json":
            path.write_text(json.dumps(self.summary(), indent=2) + "\n")
        elif path.suffix in ("", ".npz"):
            np.savez(
                path,
                **vars(self),
                node_features=FEATURES,
                edge_features=_EDGE_FEATURES,
            )
        else:
            raise ValueError("Choose .npz, .json or .pt")


def build_graph(design, library, include_outputs=True):
    """Resolve bit-level drivers. Input variables in cell expressions override pin heuristics."""
    names, types, features = [], [], []
    drivers, sinks = defaultdict(list), defaultdict(list)
    unknown = sorted({c for c, _ in design.instances.values()} - set(library))
    ids = {c: i for i, c in enumerate(unknown, len(library) + 1)}

    def node(name, kind, pi=False, po=False):
        names.append(name)
        types.append(kind)
        cell = library.get(kind)
        features.append(
            [
                cell.type_id if cell else ids.get(kind, 0),
                cell.area if cell else 0,
                0,
                0,
                pi,
                po,
                *(cell.delay_stats if cell else (0, 0, 0)),
            ]
        )
        return len(names) - 1

    for port, direction in design.ports.items():
        if direction != "output":
            for bit in design.bits(port):
                drivers[bit].append((node(bit, "PI", pi=True), "PI"))
    for name, (kind, pins) in design.instances.items():
        i = node(name, kind)
        inputs = set(re.findall(IDENT, library[kind].bool_expr)) if kind in library else set()
        for pin, net in pins:
            role = pin.upper()
            if role in {"VPWR", "VGND", "VPB", "VNB", "VDD", "VSS"}:
                continue
            output = pin not in inputs and (role in OUTPUTS or bool(inputs))
            for bit in design.bits(net):
                (drivers if output else sinks)[bit].append((i, pin))
    if include_outputs:
        for port, direction in design.ports.items():
            if direction != "input":
                for bit in design.bits(port):
                    name = bit if direction == "output" else bit + ":out"
                    sinks[bit].append((node(name, "PO", po=True), "PO"))

    aliases = {}
    for lhs, rhs in design.assigns:
        for dst, src in zip(design.bits(lhs), design.bits(rhs), strict=True):
            aliases[dst] = src
    edges, roles, nets = [], [], []
    for net, consumers in sinks.items():
        key = net
        visited = set()
        while key in aliases:
            if key in visited:
                raise ValueError("Cyclic assign")
            visited.add(key)
            key = aliases[key]
        if key in ("1'b0", "1'b1") and key not in drivers:
            drivers[key].append((node(key, f"_const{key[-1]}_"), "CONST"))
        for src, out_pin in drivers[key]:
            for dst, in_pin in consumers:
                edges.append((src, dst))
                roles.append((out_pin, in_pin))
                nets.append(net)
                features[src][3] += 1
                features[dst][2] += 1
    pin_names = sorted({p for pair in roles for p in pair})
    pin_ids = {name: i for i, name in enumerate(pin_names)}
    attr = [[pin_ids[a], pin_ids[b]] for a, b in roles]
    return Graph(
        design.module,
        names,
        types,
        np.array(features, np.float32).reshape(-1, len(FEATURES)),
        np.array(edges, np.int64).reshape(-1, 2).T,
        np.array(attr, np.int64).reshape(-1, 2),
        pin_names,
        nets,
    )


def netlist2pyg(
    input_path, cell_lib, output=None, *, anonymize=False, anonymized_v=None, include_outputs=True
):
    library = cell_lib if isinstance(cell_lib, CellLibrary) else load_cell_library(cell_lib)
    design = parse_verilog(input_path)
    if anonymize or anonymized_v:
        design = design.anonymized()
    graph = build_graph(design, library, include_outputs)
    if anonymized_v:
        path = Path(anonymized_v)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(design.verilog())
    if output:
        graph.save(output)
    return graph
