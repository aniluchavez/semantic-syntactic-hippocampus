"""Put several matplotlib-venn diagrams (each drawn at default size) on one common area scale.

Each venn2 diagram is drawn with total area normalized to 1. Zooming every axes out by
sqrt(max_union / union) makes the displayed area of each diagram proportional to its number of
encoding neurons (union of the two sets), so diagrams are comparable across panels.
"""
import numpy as np


def rescale_venns(items):
    """items: list of (ax, union_count). Axes should all have the same on-page size."""
    big_ax, big_n = max(items, key=lambda t: t[1])
    x0, x1 = big_ax.get_xlim(); y0, y1 = big_ax.get_ylim()
    hw, hh = (x1 - x0) / 2, (y1 - y0) / 2
    for ax, n in items:
        f = np.sqrt(big_n / max(n, 1))
        a, b = ax.get_xlim(); c, d = ax.get_ylim()
        cx, cy = (a + b) / 2, (c + d) / 2
        ax.set_xlim(cx - hw * f, cx + hw * f)
        ax.set_ylim(cy - hh * f, cy + hh * f)
        ax.set_aspect("equal", adjustable="box")
