"""
netplot - plot helpers shared by the analysis scripts.

Every figure uses the same colour and marker for a sector, so a coin can be followed from
figure to figure. Colours come from a validated categorical palette: the five hues below keep
every pair distinguishable (all-pairs check); Meme (two coins) is drawn in ink. Marker shape
and the ticker label are the second channel, so sector identity never relies on colour alone.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

SECTOR_ORDER = ["L1", "DeFi", "Infrastructure", "Payments", "Consumer", "Meme"]
SECTOR_NAMES = {"L1": "L1 platforms", "DeFi": "DeFi", "Infrastructure": "Infrastructure",
                "Payments": "Payments", "Consumer": "Gaming, metaverse & social", "Meme": "Meme"}
SECTOR_COLORS = {"L1": "#2a78d6", "DeFi": "#e34948", "Infrastructure": "#1baf7a",
                 "Payments": "#eda100", "Consumer": "#008300", "Meme": "#52514e"}
SECTOR_MARKERS = {"L1": "o", "DeFi": "s", "Infrastructure": "^", "Payments": "D",
                  "Consumer": "v", "Meme": "P"}
SPARE_COLORS = ["#6250d6", "#52514e", "#898781"]   # violet, dark grey, grey: communities without a sector colour
OTHER = "#c3c2b7"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
BLUES = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
BLUES_R = LinearSegmentedColormap.from_list("blues_r", BLUE_RAMP[::-1])


def style() -> None:
    """Quiet chart chrome: hairline axes, muted ticks, no top/right spines."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "text.color": INK, "axes.titlecolor": INK,
        "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID,
        "grid.linewidth": 0.6, "font.family": "DejaVu Sans", "savefig.dpi": 200,
        "savefig.bbox": "tight", "figure.dpi": 100,
    })


def sector_handles(sectors: pd.Series | None = None) -> list:
    """Legend handles, one marker per sector (with the number of coins if `sectors` is given)."""
    out = []
    for s in SECTOR_ORDER:
        label = SECTOR_NAMES[s] + (f" ({int((sectors == s).sum())})" if sectors is not None else "")
        out.append(Line2D([], [], ls="", marker=SECTOR_MARKERS[s], ms=7, mfc=SECTOR_COLORS[s],
                          mec=SURFACE, label=label))
    return out


def community_colors(part: pd.Series, sectors: pd.Series) -> dict:
    """A community takes the colour of its largest sector unless a community with more coins of
    that sector already took it; the others get the spare hues. So a blue community is always
    mostly L1, a red one mostly DeFi, and so on."""
    tab = pd.crosstab(part, sectors.loc[part.index]).reindex(columns=SECTOR_ORDER, fill_value=0)
    largest = tab.idxmax(axis=1)
    used, colors, spare = set(), {}, iter(SPARE_COLORS)
    for comm in tab.max(axis=1).sort_values(ascending=False, kind="stable").index:
        if largest[comm] not in used:
            colors[comm] = SECTOR_COLORS[largest[comm]]
            used.add(largest[comm])
        else:
            colors[comm] = next(spare, OTHER)
    return colors


def community_handles(part: pd.Series, sectors: pd.Series, colors: dict) -> list:
    """Legend handles such as 'C1 (22): 12 L1 platforms, 5 Infrastructure' (two largest sectors)."""
    tab = pd.crosstab(part, sectors.loc[part.index])
    out = []
    for comm, row in tab.iterrows():
        top = row[row > 0].sort_values(ascending=False, kind="stable").head(2)
        desc = ", ".join(f"{v} {SECTOR_NAMES[s]}" for s, v in top.items())
        out.append(Line2D([], [], ls="", marker="o", ms=7, mfc=colors[comm], mec=SURFACE,
                          label=f"C{comm + 1} ({row.sum()}): {desc}"))
    return out


def degree_sizes(G: nx.Graph, smin: float = 16, smax: float = 260) -> dict:
    """Marker area proportional to degree."""
    k = dict(G.degree())
    kmax = max(k.values())
    return {n: smin + (smax - smin) * (k[n] - 1) / max(kmax - 1, 1) for n in G}


def draw_network(ax, G: nx.Graph, pos: dict, sectors: pd.Series, colors: dict | None = None,
                 sizes: dict | None = None, labels=None, label_size: float = 6.5,
                 highlight=None, edge_color: str = AXIS, edge_width: float = 0.5) -> None:
    """Nodes shaped by sector and coloured by sector (default) or by `colors` (node -> colour).
    `labels`: None = every node, otherwise the nodes to label. `highlight`: edges drawn darker
    on top (e.g. the MST inside the PMFG)."""
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_color, width=edge_width)
    if highlight is not None:
        nx.draw_networkx_edges(G, pos, edgelist=list(highlight), ax=ax, edge_color=INK2, width=1.0)
    sizes = sizes or {n: 40 for n in G}
    for s in SECTOR_ORDER:
        nodes = [n for n in G if sectors[n] == s]
        if not nodes:
            continue
        xy = np.array([pos[n] for n in nodes])
        ax.scatter(xy[:, 0], xy[:, 1], s=[sizes[n] for n in nodes], marker=SECTOR_MARKERS[s],
                   c=[colors[n] if colors else SECTOR_COLORS[s] for n in nodes],
                   edgecolors=SURFACE, linewidths=0.8, zorder=3)
    for n in (list(G) if labels is None else labels):
        ax.annotate(n, pos[n], xytext=(0, np.sqrt(sizes[n]) / 2 + 1.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=label_size, color=INK, zorder=4)
    ax.set_axis_off()
    ax.margins(0.03)
