"""DEF and Bookshelf geometry. Grid entries are wire microns per square micron."""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from layout_generator.verifier import verify_layout


@dataclass
class LayoutMetricsReport:
    format: str
    dbu_per_um: float
    component_count: int
    pin_count: int
    total_net_count: int
    routed_net_count: int
    hpwl_net_count: int
    unresolved_net_count: int
    total_wirelength_dbu: float
    total_wirelength_um: float
    die_width_dbu: float
    die_height_dbu: float
    die_area_dbu2: float
    die_width_um: float
    die_height_um: float
    die_area_um2: float
    core_width_dbu: float
    core_height_dbu: float
    core_area_dbu2: float
    core_width_um: float
    core_height_um: float
    core_area_um2: float
    density: float | None
    grid_size: int
    congestion_grid: np.ndarray
    max_bin_wire_density: float
    avg_bin_wire_density: float
    congestion_ratio: float
    wirelength_density: float
    overlap_pair_count: int | None
    out_of_bounds_count: int | None
    pin_out_of_cell_count: int | None
    is_legal: bool | None
    die_area_basis: str

    def to_dict(self):
        data = asdict(self)
        data["congestion_grid"] = self.congestion_grid.tolist()
        return data

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)

    def to_text(self):
        return "\n".join(
            [
                f"Layout metrics ({self.format})",
                f"Units: {self.dbu_per_um:g} DBU/um",
                f"Components: {self.component_count}   Pins: {self.pin_count}",
                f"Nets: {self.total_net_count}   Routed: {self.routed_net_count}   "
                f"HPWL: {self.hpwl_net_count}   Unresolved: {self.unresolved_net_count}",
                f"Total wirelength: {self.total_wirelength_dbu:g} DBU ({self.total_wirelength_um:g} um)",
                f"Die ({self.die_area_basis}): {self.die_width_um:g} x {self.die_height_um:g} um   "
                f"Area: {self.die_area_um2:g} um^2 ({self.die_area_dbu2:g} DBU^2)",
                f"Core: {self.core_width_um:g} x {self.core_height_um:g} um   "
                f"Area: {self.core_area_um2:g} um^2 ({self.core_area_dbu2:g} DBU^2)",
                f"Congestion ({self.grid_size}x{self.grid_size})",
                f"Max bin wire density: {self.max_bin_wire_density:g}   "
                f"Avg bin wire density: {self.avg_bin_wire_density:g} um/um^2",
                f"Congestion ratio: {self.congestion_ratio:g}",
                f"Wirelength density: {self.wirelength_density:g} um/um^2",
                f"Placement density: {self.density}   Legal: {self.is_legal}   "
                f"Overlap pairs: {self.overlap_pair_count}",
            ]
        )


@dataclass
class _Layout:
    units: float
    bounds: tuple
    area: float
    core: tuple
    count: int
    pins: int
    centers: dict = field(default_factory=dict)
    sizes: dict = field(default_factory=dict)
    offsets: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    basis: str = "rectangle"
    routed: int = 0
    estimated: int = 0
    unresolved: int = 0

    def hpwl(self, points):
        # Embed each bounding box as one horizontal and one vertical leg.
        if len(points) < 2 or None in points:
            self.unresolved += 1
            return
        a, b, c, d = _box(points)
        self.segments.extend([((a, b), (c, b)), ((c, b), (c, d))])
        self.estimated += 1

    def verify(self):
        if not self.count or len(self.sizes) != self.count:
            return None
        origin = np.array(self.bounds[:2])
        scale = 2 / (np.array(self.bounds[2:]) - origin)
        ids = {name: i for i, name in enumerate(self.sizes)}
        positions = (np.array([self.centers[k] for k in ids]) - origin) * scale - 1
        return verify_layout(
            SimpleNamespace(
                positions=positions,
                sizes=np.array(list(self.sizes.values())) * scale,
                pin_owner=np.array([ids[k] for k, _, _ in self.offsets], dtype=int),
                pin_offsets=np.array([(x, y) for _, x, y in self.offsets]).reshape(-1, 2) * scale,
            )
        )


def _box(points):
    x, y = zip(*points)
    return min(x), min(y), max(x), max(y)


def _area(bounds):
    x, y, r, t = bounds
    return (r - x) * (t - y)


def _entries(text, name):
    section = re.search(rf"\b{name}\s+\d+\s*;(.*?)\bEND\s+{name}\b", text, re.S | re.I)
    return re.findall(r"-\s+([^;]+);", section[1]) if section else []


def _routes(net):
    """NEW and repeated ROUTED clauses start independent paths."""
    segments = []
    for match in re.finditer(r"(?:\+\s*(?:ROUTED|FIXED|COVER)|\bNEW)\s+\S+([^+]*)", net, re.I):
        for part in re.split(r"\bNEW\s+\S+", match[1], flags=re.I):
            prev = None
            for pair in re.findall(r"\(\s*(-?\d+|\*)\s+(-?\d+|\*)(?:\s+-?\d+)?\s*\)", part):
                if prev is None and "*" in pair:
                    raise ValueError("Missing initial route coordinate")
                point = tuple(prev[i] if v == "*" else int(v) for i, v in enumerate(pair))
                if prev is not None and prev != point:
                    segments.append((prev, point))
                prev = point
    return segments


def _def(path):
    text = re.sub(r"#[^\n]*", "", path.read_text())
    units = re.search(r"UNITS\s+DISTANCE\s+MICRONS\s+(\d+)", text, re.I)
    die = re.search(r"DIEAREA\s+([^;]+);", text, re.I)
    if not units or not die:
        raise ValueError("Missing DEF units or die area")
    u = int(units[1])
    points = [(int(x), int(y)) for x, y in re.findall(r"\(\s*(-?\d+)\s+(-?\d+)\s*\)", die[1])]
    bounds = _box(points)
    area = _area(bounds)
    basis = "rectangle"
    if len(points) > 2:
        edges = list(zip(points, points[1:] + points[:1]))
        if all(x == a or y == b for (x, y), (a, b) in edges):
            area = abs(sum(x * b - y * a for (x, y), (a, b) in edges)) / 2
            basis = "polygon"
        else:
            basis = "bounding box (non-rectilinear DIEAREA)"
    props = {
        k.upper(): float(v) * u
        for k, v in re.findall(
            r"FE_CORE_BOX_((?:LL|UR)_[XY])\s+(?:REAL|INTEGER)\s+([+\-.\deE]+)", text, re.I
        )
    }
    core = tuple(props[k] for k in ("LL_X", "LL_Y", "UR_X", "UR_Y")) if len(props) == 4 else bounds
    components, pins = _entries(text, "COMPONENTS"), _entries(text, "PINS")
    layout = _Layout(u, bounds, area, core, len(components), len(pins), basis=basis)
    pin_locations = {}
    for is_pin, entries in ((False, components), (True, pins)):
        for entry in entries:
            name, master = entry.split()[:2]
            p = re.search(
                r"\+\s*(?:PLACED|FIXED|COVER)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*(\w+)", entry, re.I
            )
            if not p:
                continue
            x, y = int(p[1]), int(p[2])
            if is_pin:
                pin_locations[name] = (x, y)
                continue
            size = re.fullmatch(r"(?:MACRO|CELL)_(\d+)_(\d+)", master)
            if size:
                w, h = int(size[1]), int(size[2])
                if p[3].upper() in ("W", "E", "FW", "FE"):
                    w, h = h, w
                layout.sizes[name] = (w, h)
                x, y = x + w / 2, y + h / 2
            layout.centers[name] = (x, y)
    for entry in _entries(text, "NETS"):
        segments = _routes(entry)
        if segments:
            layout.segments.extend(segments)
            layout.routed += 1
        else:
            terms = re.findall(r"\(\s*(\S+)\s+([^\s)]+)\s*\)", entry.split("+")[0])
            layout.hpwl(
                [
                    pin_locations.get(pin) if name.upper() == "PIN" else layout.centers.get(name)
                    for name, pin in terms
                ]
            )
    return layout


def _lines(path):
    with path.open() as f:
        for line in f:
            line = line.partition("#")[0].strip()
            if line and not line.startswith(("UCLA", "Num")):
                yield line.split()


def _rows(path):
    bounds = []
    if path.exists():
        y = h = pitch = None
        for row in _lines(path):
            if row[0] == "Coordinate":
                y = float(row[-1])
            elif row[0] == "Height":
                h = float(row[-1])
            elif row[0] in ("Sitewidth", "Sitespacing"):
                pitch = float(row[-1])
            elif row[0] == "SubrowOrigin":
                if None in (y, h, pitch):
                    raise ValueError("Incomplete row geometry")
                x = float(row[2])
                bounds.extend([(x, y), (x + pitch * int(row[-1]), y + h)])
    return _box(bounds) if bounds else None


def _orient(x, y, orient):
    return {
        "N": (x, y),
        "S": (-x, -y),
        "E": (y, -x),
        "W": (-y, x),
        "FN": (-x, y),
        "FS": (x, -y),
        "FE": (y, x),
        "FW": (-y, -x),
    }[orient]


def _bookshelf(path, units):
    aux = path.with_suffix(".aux")
    files = {s: path.with_suffix(s) for s in (".nodes", ".nets", ".pl", ".scl")}
    if aux.exists():
        for token in aux.read_text().split():
            item = aux.parent / token
            if item.suffix in files:
                files[item.suffix] = item
    sizes = {name: (float(w), float(h)) for name, w, h, *_ in _lines(files[".nodes"])}
    centers, orientations, corners = {}, {}, []
    for name, x, y, *rest in _lines(files[".pl"]):
        orient = rest[1] if len(rest) > 1 else "N"
        orientations[name] = orient
        w, h = sizes[name]
        if orient in ("W", "E", "FW", "FE"):
            w, h = sizes[name] = (h, w)
        a, b = float(x), float(y)
        centers[name] = (a + w / 2, b + h / 2)
        corners.extend([(a, b), (a + w, b + h)])
    if centers.keys() != sizes.keys():
        raise ValueError("Missing Bookshelf placement")
    bounds = _rows(files[".scl"]) or _box(corners)
    layout = _Layout(units, bounds, _area(bounds), bounds, len(sizes), 0, centers, sizes)
    rows = _lines(files[".nets"])
    for row in rows:
        if row[0] != "NetDegree":
            raise ValueError("Expected NetDegree")
        points = []
        for _ in range(int(row[2])):
            pin = next(rows, None)
            if not pin:
                raise ValueError("Incomplete net")
            name = pin[0]
            x, y = centers[name]
            dx, dy = map(float, pin[-2:]) if ":" in pin else (0, 0)
            dx, dy = _orient(dx, dy, orientations[name])
            layout.offsets.append((name, dx, dy))
            points.append((x + dx, y + dy))
        layout.pins += len(points)
        layout.hpwl(points)
    return layout


def _grid(layout, n):
    """Split wire lengths at bin boundaries, with row zero at the bottom."""
    grid = np.zeros((n, n))
    x0, y0, x1, y1 = layout.bounds
    width, height = (x1 - x0) / n, (y1 - y0) / n
    total = 0.0
    for (x, y), (r, t) in layout.segments:
        total += abs(r - x) + abs(t - y)
        for a, b, c, step, other, arr in (
            (x - x0, r - x0, y - y0, width, height, grid),
            (y - y0, t - y0, r - x0, height, width, grid.T),
        ):
            if a == b:
                continue
            lo, hi = sorted((a, b))
            row = min(n - 1, max(0, int(c / other)))
            for col in range(max(0, int(lo / step)), min(n, int(hi / step) + 1)):
                arr[row, col] += min(hi, (col + 1) * step) - max(lo, col * step)
    return total, grid * layout.units / (width * height)


def extract_layout_metrics(path, grid_size=32, *, dbu_per_um=2000):
    """Bookshelf lacks units. Default to the companion DEF export's DBU scale."""
    path = Path(path)
    if path.suffix.lower() == ".def":
        layout = _def(path)
        kind = "DEF"
    elif path.suffix.lower() in (".aux", ".nodes", ".pl", ".nets"):
        layout = _bookshelf(path, dbu_per_um)
        kind = "Bookshelf"
    else:
        raise ValueError("Expected DEF or Bookshelf")
    u = layout.units
    if grid_size < 1 or u <= 0 or layout.area <= 0 or _area(layout.core) <= 0:
        raise ValueError("Invalid grid, units or geometry")
    total, grid = _grid(layout, grid_size)
    peak, avg = float(grid.max()), float(grid.mean())
    legal = layout.verify()
    geometry = {}
    for name, box, area in (
        ("die", layout.bounds, layout.area),
        ("core", layout.core, _area(layout.core)),
    ):
        for dim, value, power in (
            ("width", box[2] - box[0], 1),
            ("height", box[3] - box[1], 1),
            ("area", area, 2),
        ):
            key = name + "_" + dim
            geometry[key + "_dbu" + ("2" if power == 2 else "")] = value
            geometry[key + "_um" + ("2" if power == 2 else "")] = value / u**power
    return LayoutMetricsReport(
        kind,
        u,
        layout.count,
        layout.pins,
        layout.routed + layout.estimated + layout.unresolved,
        layout.routed,
        layout.estimated,
        layout.unresolved,
        total,
        total / u,
        **geometry,
        density=legal.actual_density * _area(layout.bounds) / layout.area if legal else None,
        grid_size=grid_size,
        congestion_grid=grid,
        max_bin_wire_density=peak,
        avg_bin_wire_density=avg,
        congestion_ratio=peak / avg if avg else 0.0,
        wirelength_density=total * u / layout.area,
        overlap_pair_count=legal.overlap_pair_count if legal else None,
        out_of_bounds_count=legal.out_of_bounds_count if legal else None,
        pin_out_of_cell_count=legal.pin_out_of_cell_count if legal else None,
        die_area_basis=layout.basis,
        is_legal=legal.is_legal if legal else None,
    )
