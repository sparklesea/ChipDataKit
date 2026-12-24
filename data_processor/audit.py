"""Reverify generator snapshots one sample at a time. Group companion exports by stem."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np

from layout_generator.config import EVENTS
from layout_generator.exporter import load_npz
from layout_generator.verifier import verify_layout

from .layout_metrics import extract_layout_metrics


class _Snapshot(NamedTuple):
    nodes: int
    legal: bool | None
    fingerprint: str
    event: str | None = None


def _snapshot(path):
    if path.suffix == ".npz":
        sample = load_npz(path)
        report = verify_layout(sample)
        n = sample.num_nodes
        if sample.config.num_nodes != n:
            raise ValueError("Inconsistent node count")
        pins = sample.edge_pins
        if (
            pins.shape != (2, sample.num_nets)
            or np.any(pins < 0)
            or np.any(pins >= len(sample.pin_owner))
            or not np.array_equal(sample.edge_index[:, : sample.num_nets], sample.pin_owner[pins])
            or not np.array_equal(
                sample.edge_index[:, sample.num_nets :], sample.pin_owner[pins[::-1]]
            )
        ):
            raise ValueError("Inconsistent graph connectivity")
        digest = hashlib.sha256()
        for array in (
            sample.positions,
            sample.sizes,
            sample.is_macro,
            sample.is_ports,
            sample.pin_owner,
            sample.pin_offsets,
            sample.pin_is_source,
            sample.edge_pins,
        ):
            digest.update(str(array.shape).encode())
            digest.update(np.ascontiguousarray(array).view(np.uint8))
        event = None
        with np.load(path, allow_pickle=False) as data:
            if "event_type" in data:
                event = str(data["event_type"])
                mapping, changed = data["old_to_new_idx"], data["changed_mask"]
                old = n - (event == "add") + (event == "delete")
                if (
                    event not in EVENTS
                    or mapping.shape != (old,)
                    or changed.shape != (n,)
                    or not np.array_equal(mapping[mapping != -1], np.arange(min(n, old)))
                ):
                    raise ValueError("Invalid ECO mapping")
        return _Snapshot(n, report.is_legal, digest.hexdigest(), event)
    metrics = extract_layout_metrics(path, grid_size=1)
    digest = hashlib.sha256()
    files = (
        [path]
        if path.suffix == ".def"
        else [path.with_suffix(ext) for ext in (".nodes", ".nets", ".pl")]
    )
    for file in files:
        with file.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
    return _Snapshot(metrics.component_count, metrics.is_legal, digest.hexdigest())


def dataset_audit(input_dir, json_out=None):
    """Count bases and ECO snapshots individually. Sequence count follows events.json manifests."""
    root = Path(input_dir)
    if not root.is_dir():
        raise NotADirectoryError(root)
    groups = defaultdict(dict)
    manifests = []
    for path in sorted(root.rglob("*")):
        if path.name == "events.json":
            manifests.append(path)
        if path.suffix in (".npz", ".aux", ".nodes", ".def"):
            groups[path.with_suffix("")][path.suffix] = path
    failures, sizes, snapshots = {}, [], {}
    fingerprints, duplicates = {}, {}
    legal = unknown = events = 0
    for stem, formats in groups.items():
        if ".aux" in formats:
            formats.pop(".nodes", None)
        try:
            results = [
                _snapshot(formats[ext])
                for ext in (".npz", ".aux", ".nodes", ".def")
                if ext in formats
            ]
            n, _, fingerprint, event = results[0]
            if any(r.nodes != n for r in results):
                raise ValueError("Companion node counts differ")
            statuses = [r.legal for r in results]
            is_legal = all(statuses)
            legal += is_legal
            unknown += None in statuses and False not in statuses
            relative = str(stem.relative_to(root))
            if fingerprint in fingerprints:
                duplicates[relative] = fingerprints[fingerprint]
            else:
                fingerprints[fingerprint] = relative
            sizes.append(n)
            events += event is not None
            snapshots[stem] = _Snapshot(n, is_legal, fingerprint, event)
        except (OSError, ValueError, KeyError, IndexError, TypeError, BadZipFile, EOFError) as exc:
            failures[str(stem.relative_to(root))] = str(exc)
    sequences = []
    legal_sequences = 0
    for manifest in manifests:
        try:
            data = json.loads(manifest.read_text())
            entries = data["events"]
            sequence = [snapshots[manifest.parent / "base"]]
            if len(entries) != data["config"]["num_events"] or not entries:
                raise ValueError("Incomplete sequence")
            paths = set()
            for entry in entries:
                path = manifest.parent / entry["path"]
                snapshot = snapshots[path.with_suffix("")]
                parent = sequence[-1] if data["config"]["sequential"] else sequence[0]
                delta = (snapshot.event == "add") - (snapshot.event == "delete")
                if (
                    snapshot.event != entry["event_type"]
                    or path in paths
                    or snapshot.nodes != parent.nodes + delta
                ):
                    raise ValueError("Inconsistent event sequence")
                sequence.append(snapshot)
                paths.add(path)
            legal_sequences += all(s.legal for s in sequence)
            sequences.append(tuple((s.fingerprint, s.event) for s in sequence))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures[str(manifest.relative_to(root))] = str(exc)
    count = len(groups)
    unique = len(fingerprints)
    unique_sequences = len(set(sequences))
    values = sizes or [0]
    result = dict(
        total_samples=count,
        parsed_samples=len(sizes),
        total_logic_nodes=sum(sizes),
        node_mean=float(np.mean(values)),
        node_std=float(np.std(values)),
        node_median=float(np.median(values)),
        node_p95=float(np.percentile(values, 95)),
        node_max=max(values),
        failed_parse_count=len(failures),
        failures=failures,
        legal_samples=legal,
        unknown_legality_count=unknown,
        unique_samples=unique,
        duplicate_count=len(duplicates),
        duplicate_of=duplicates,
        legality_percent=100 * legal / max(count, 1),
        uniqueness_percent=100 * unique / max(count, 1),
        all_legal=bool(count and legal == count and not failures),
        all_unique=bool(count and unique == count and not failures),
        eco_event_count=events,
        sequence_count=len(sequences),
        manifest_count=len(manifests),
        legal_sequence_count=legal_sequences,
        sequence_legality_percent=100 * legal_sequences / max(1, len(manifests)),
        sequence_uniqueness_percent=100 * unique_sequences / max(1, len(manifests)),
        unique_sequence_count=unique_sequences,
    )
    if json_out:
        out = Path(json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
