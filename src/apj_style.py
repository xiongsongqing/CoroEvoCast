# -*- coding: utf-8 -*-
"""
Unified Astrophysical Journal (ApJ) & Solar Physics publication style helpers
(Times New Roman / STIX serif typography, 4-sided enclosed axes with inward ticks).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

PAL = {
    "joint": "#C84B00",
    "joint_fill": "#E66101",
    "joint_dark": "#7F2704",
    "aia": "#0066A2",
    "aia_dark": "#083D77",
    "c2": "#2B8CBE",
    "abl": "#5C6B73",
    "clim": "#8C969E",
    "amber": "#D9822B",
    "teal": "#008066",
    "ink": "#1A202C",
    "muted": "#4A5568",
    "grid": "#CBD5E1",
}


def apply_apj_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.90,
        "axes.edgecolor": PAL["ink"],
        "axes.labelcolor": PAL["ink"],
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.3,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.2,
        "ytick.major.size": 4.2,
        "xtick.minor.size": 2.2,
        "ytick.minor.size": 2.2,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.minor.width": 0.65,
        "ytick.minor.width": 0.65,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "xtick.color": PAL["ink"],
        "ytick.color": PAL["ink"],
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def style_apj_ax(
    ax: plt.Axes,
    grid_axis: str = "both",
    minor_x: bool = True,
    minor_y: bool = True,
) -> None:
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.90)
        ax.spines[side].set_color(PAL["ink"])
    ax.tick_params(
        which="both",
        direction="in",
        top=True,
        right=True,
        bottom=True,
        left=True,
        colors=PAL["ink"],
    )
    if minor_x:
        try:
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        except Exception:
            pass
    if minor_y:
        try:
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        except Exception:
            pass
    if grid_axis != "none":
        ax.grid(
            True,
            which="major",
            axis=grid_axis,
            linestyle=":",
            linewidth=0.55,
            alpha=0.48,
            color=PAL["grid"],
            zorder=0,
        )
    ax.set_axisbelow(True)


def panel_title(ax: plt.Axes, tag: str, text: str) -> None:
    ax.set_title(
        f"{tag}  {text}",
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        pad=6.5,
        color=PAL["ink"],
    )


def save_apj_pair(fig: plt.Figure, stem: str, out_dir: Path, dpi: int = 450) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / f"{stem}.png"
    pdf_p = out_dir / f"{stem}.pdf"
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight", pad_inches=0.10, facecolor="white")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.10, facecolor="white")
    plt.close(fig)
    print(f"[Plot] Saved {png_p} & {pdf_p.name}")
