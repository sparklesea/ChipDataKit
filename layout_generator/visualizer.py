"""Headless vector collections for placement and ECO figures."""

from pathlib import Path

import numpy as np


def visualize(sample, path, *, show_nets=False, event=None, dpi=300):
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    fig = Figure(figsize=(6, 6.35), facecolor="white", layout="constrained")
    ax = fig.subplots()
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(color="#24364a", linewidth=0.8)
    blue, teal, orange = "#b6d8ea", "#117367", "#ed9233"
    colors = np.where(sample.is_macro, teal, blue)
    labels = [Patch(color=blue, label="Standard cell")]
    if sample.is_macro.any():
        labels.append(Patch(color=teal, label="Macro"))
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.5
    if event is not None:
        colors[event.changed_mask] = orange
        labels.append(Patch(color=orange, label="Changed"))
    vertices = sample.positions[:, None] + sample.sizes[:, None] * corners
    ax.add_collection(
        PolyCollection(vertices, facecolors=colors, edgecolors="#344960", linewidths=0.24)
    )
    if show_nets:
        idx = sample.edge_pins.T
        xy = sample.positions[sample.pin_owner[idx]] + sample.pin_offsets[idx]
        ax.add_collection(LineCollection(xy, linewidths=0.38, colors="#233551", alpha=0.24))
    if event is not None:
        old = event.pre
        removed = event.old_to_new_idx < 0
        if removed.any():
            outline = old.positions[removed, None] + old.sizes[removed, None] * corners
            ax.add_collection(
                PolyCollection(
                    outline,
                    facecolors="none",
                    edgecolors="#b72238",
                    linestyles="--",
                    linewidths=1.2,
                    zorder=3,
                )
            )
            labels.append(Patch(fill=False, edgecolor="#b72238", label="Deleted"))
    ax.legend(
        handles=labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        ncol=len(labels),
        fontsize=9,
    )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, facecolor="white")
    return p
