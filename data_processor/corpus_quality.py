"""Bounded-buffer RTL statistics and reproducible diversity scores in [0, 1]."""

import csv
import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from .audit import dataset_audit

__all__ = ["analyze_file", "evaluate_diversity", "dataset_audit", "count_lines"]

KEYWORDS = (
    "module",
    "input",
    "output",
    "inout",
    "wire",
    "reg",
    "assign",
    "always",
    "initial",
    "if",
    "else",
    "case",
    "for",
    "generate",
    "parameter",
)
CHUNK = 1 << 20
_WORD = re.compile(rb"[\w$]+|//|/\*|[\"/;,:()\[\]{}=]")
_END = {
    "block": re.compile(rb"\*/"),
    "line": re.compile(rb"\n"),
    "string": re.compile(rb'\\.|"', re.S),
}


def _chunks(path, stats):
    size = lines = 0
    last = b""
    with Path(path).open("rb") as stream:
        while chunk := stream.read(CHUNK):
            lines += chunk.count(b"\n")
            size += len(chunk)
            last = chunk[-1:]
            yield chunk
    stats.update(size_bytes=size, line_count=lines + int(bool(last) and last != b"\n"))


def count_lines(path):
    stats = {}
    for _ in _chunks(path, stats):
        pass
    return stats["line_count"]


def _tokens(chunks):
    """Carry one partial token, including split comment delimiters, between reads."""
    state, tail = "", b""
    for chunk in chunks:
        buf = tail + chunk
        tail, i = b"", 0
        while i < len(buf):
            m = (_END[state] if state else _WORD).search(buf, i)
            if not m:
                if (
                    state == "block"
                    and buf.endswith(b"*")
                    or state == "string"
                    and buf.endswith(b"\\")
                ):
                    tail = buf[-1:]
                break
            i, token = m.end(), m[0]
            if state:
                if state != "string" or token == b'"':
                    state = ""
            elif i == len(buf) and (token == b"/" or re.match(rb"[\w$]", token)):
                tail = token[:64]
            elif token in (b"/*", b"//", b'"'):
                state = {b"/*": "block", b"//": "line", b'"': "string"}[token]
            else:
                yield token.decode()
    if tail and not state:
        yield tail.decode()


def _source(path):
    lower = str(path).lower()
    for label in (
        "opencores",
        "github",
        "iscas",
        "itc99",
        "epfl",
        "iwls",
        "vtr",
        "yosys",
        "verilog_eval",
        "synthetic",
        "generated",
    ):
        if label in lower:
            return label
    return path.parts[0] if len(path.parts) > 1 else "unknown"


def analyze_file(path, root=None):
    """Count declared names, not bus bits. Average line length includes line endings."""
    path = Path(path)
    rel = path.relative_to(root) if root else Path(path.name)
    family = re.split(r"[_\-.]", rel.stem)[0].lower()
    stats = dict(path=str(rel), source=_source(rel), family=family)
    counts = Counter()
    keywords = dict.fromkeys(KEYWORDS, 0)
    decl = ""
    expect = False
    depth = decl_depth = 0
    for token in _tokens(_chunks(path, stats)):
        if token in keywords:
            keywords[token] += 1
        if token in ("(", "[", "{"):
            depth += 1
        elif token in (")", "]", "}"):
            depth -= 1
            if depth < decl_depth:
                decl = ""
        elif token == ";":
            decl = ""
        elif token in ("input", "output", "inout", "reg", "wire", "logic"):
            if token in ("input", "output", "inout"):
                decl = "port"
            elif decl != "port":
                decl = token
            decl_depth, expect = depth, True
        elif decl and depth == decl_depth:
            if token == ",":
                expect = True
            elif (
                expect
                and token not in ("signed", "unsigned", "integer", "tri", "var")
                and re.match(r"[a-zA-Z_$]", token)
            ):
                counts[decl] += 1
                expect = False
    stats.update(
        avg_line_length=stats["size_bytes"] / max(stats["line_count"], 1),
        module_count=keywords["module"],
        port_count=counts["port"],
        wire_count=counts["wire"],
        reg_count=counts["reg"],
        keywords=keywords,
    )
    return stats


def _cv(rows, key):
    values = [r[key] for r in rows]
    return float(np.std(values) / np.mean(values)) if any(values) else 0.0


def _bounded(cv):
    return cv / (1 + cv)


def _jaccard(rows):
    profiles = Counter(frozenset(k for k, v in row["keywords"].items() if v) for row in rows)
    total = sum(
        profiles[a] * profiles[b] * (1 - len(a & b) / len(a | b))
        for a, b in combinations(profiles, 2)
    )
    return total / max(1, math.comb(len(rows), 2))


def _summary(rows):
    sources, families = Counter(), defaultdict(list)
    for row in rows:
        sources[row["source"]] += 1
        families[row["family"]].append(row)
    size = {k + "_cv": _cv(rows, k) for k in ("size_bytes", "line_count", "avg_line_length")}
    structure = {
        k + "_cv": _cv(rows, k) for k in ("module_count", "port_count", "wire_count", "reg_count")
    }
    entropy = -sum((n / len(rows)) * math.log(n / len(rows)) for n in sources.values())
    intra = {}
    for family, group in families.items():
        if len(group) < 2:
            continue
        size_cv, line_cv = _cv(group, "size_bytes"), _cv(group, "line_count")
        distance = _jaccard(group)
        intra[family] = dict(
            files=len(group),
            jaccard_distance=distance,
            size_cv=size_cv,
            line_cv=line_cv,
            score=(distance + _bounded(size_cv) + _bounded(line_cv)) / 3,
        )
    syntax = _jaccard(rows)
    dims = dict(
        size_diversity=dict(**size, score=sum(map(_bounded, size.values())) / len(size)),
        structural_diversity=dict(
            **structure, score=sum(map(_bounded, structure.values())) / len(structure)
        ),
        syntactic_diversity=dict(
            keyword_totals={k: sum(r["keywords"][k] for r in rows) for k in KEYWORDS},
            jaccard_distance=syntax,
            score=syntax,
        ),
        source_distribution=dict(
            counts=dict(sources), score=entropy / math.log(max(2, len(sources)))
        ),
        intra_family_diversity=dict(
            families=intra, score=sum(d["score"] for d in intra.values()) / max(1, len(intra))
        ),
    )
    return dict(
        total_files=len(rows),
        dimensions=dims,
        overall_diversity_score=sum(d["score"] for d in dims.values()) / len(dims),
    )


def evaluate_diversity(input_dir, csv_out=None, json_out=None):
    """Equal-weight mean of bounded CV, keyword Jaccard and normalized source entropy scores."""
    root = Path(input_dir)
    if not root.is_dir():
        raise NotADirectoryError(root)
    rows = [
        analyze_file(p, root)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".v", ".vh", ".sv", ".svh")
    ]
    if csv_out:
        path = Path(csv_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "path",
            "source",
            "family",
            "size_bytes",
            "line_count",
            "avg_line_length",
            "module_count",
            "port_count",
            "wire_count",
            "reg_count",
            *KEYWORDS,
        ]
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row | row["keywords"])
    summary = _summary(rows)
    if json_out:
        path = Path(json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
