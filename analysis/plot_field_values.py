"""Draw medium 11v11 pitch maps from the spatial decision-outcome tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, SymLogNorm
from matplotlib.patches import Arc, Circle, Rectangle
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).resolve().parent / "runs/action-goal-values"
LENGTH, WIDTH = 108.8, 70.224
INK, MUTED = "#182c37", "#415965"
NET_COLORS = ["#a4441c", "#dc8e62", "#f4d9c6", "#f5f3eb", "#d0e4e7", "#71acb9", "#19536d"]
PROB_COLORS = ["#f6f4e9", "#cfe4e4", "#8fbfc8", "#4a97ae", "#1d6e89", "#103e56"]


def palette(colors, name):
    cmap = LinearSegmentedColormap.from_list(name, colors)
    cmap.set_bad("#d6d8d5")
    return cmap


def pitch(ax):
    # All coordinates are in metres, with positive y down the screen.
    stroke = dict(fill=False, edgecolor="#42565c", linewidth=.85, alpha=.7, zorder=2)
    ax.add_patch(Rectangle((0, 0), LENGTH, WIDTH, **stroke))
    ax.plot([LENGTH/2]*2, [0, WIDTH], color=stroke["edgecolor"], linewidth=.75, alpha=.67)
    ax.add_patch(Circle((LENGTH/2, WIDTH/2), 9.15, **stroke))
    for right in (False, True):
        goal = LENGTH if right else 0
        sign = -1 if right else 1
        for depth, span in [(16.5, 40.32), (5.5, 18.32)]:
            ax.add_patch(Rectangle((goal-depth if right else goal, (WIDTH-span)/2), depth, span, **stroke))
        ax.add_patch(Rectangle((goal if right else -1.5, (WIDTH-7.32)/2), 1.5, 7.32, **stroke))
        ax.add_patch(Arc((goal+sign*11, WIDTH/2), 18.3, 18.3, theta1=127 if right else -53,
                         theta2=233 if right else 53, **stroke))
    ax.set(xlim=(-2, LENGTH+2), ylim=(WIDTH+.5, -.5), aspect="equal")
    ax.axis("off")


def field(ax, rows, cmap, norm, net=False, annotate=False):
    n, gf, ga, seeds = rows.T
    supported = (n >= 30) & (seeds >= 5)
    values = np.where(supported, (gf-ga if net else gf) * 100 / np.maximum(1, n), np.nan).reshape(9, 16)
    im = ax.imshow(values, extent=(0, LENGTH, WIDTH, 0), origin="upper", aspect="equal",
                   cmap=cmap, norm=norm, interpolation="nearest", zorder=0)
    pitch(ax)
    if annotate:
        for col in (0, 4, 8, 13):
            value = values[4, col]
            x, y = (col+.5)*LENGTH/16, WIDTH/2
            rgba = cmap(norm(value))
            brightness = .2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            ax.text(x, y, f"{value:+.0f}", ha="center", va="center", color="white" if brightness < .60 else INK,
                    fontsize=10, fontweight="bold", zorder=4,
                    bbox=dict(boxstyle="round,pad=.15", fc=rgba, ec="none"))
    return im


def add_text(fig, y, message, size, color=INK, bold=False):
    fig.text(.055, y, message, ha="left", va="top", color=color, fontsize=size,
             fontweight="bold" if bold else "normal")


def value_figure(location):
    fig = plt.figure(figsize=(12, 5.7), facecolor="white")
    add_text(fig, .955, "Where is the ball worth the most?", 24, bold=True)
    add_text(fig, .878, "Medium 11v11   ·   Chance Inkling scores minus chance it concedes in the next 10 seconds", 12)
    colormap = palette(NET_COLORS, "net-goals")
    norm = SymLogNorm(linthresh=7, linscale=.85, vmin=-55, vmax=55, base=10)
    for i, (phase, name) in enumerate([(0, "Inkling’s controlled player has the ball"), (2, "The opponent has the ball")]):
        x = .052 + i*.466
        ax = fig.add_axes((x, .294, .431, .465))
        field(ax, location[phase], colormap, norm, net=True, annotate=True)
        ax.set_title(name, loc="left", color=INK, pad=8, fontsize=14, fontweight="bold")
        fig.text(x+.008, .267, "OUR GOAL", fontsize=9, color=MUTED, ha="left")
        fig.text(x+.421, .267, "ATTACK  →", fontsize=9, color=MUTED, ha="right")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=colormap), cax=fig.add_axes([.215, .149, .57, .028]),
                      orientation="horizontal", ticks=[-50, -20, -5, 0, 5, 20, 50])
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, length=3, colors=INK)
    fig.text(.5, .068, "Net goal probability  ·  percentage points", ha="center", color=INK, fontsize=10)
    fig.savefig(OUT/"field-value-heatmap.png", dpi=180, facecolor="white")
    plt.close(fig)


def direction_figure(relative):
    fig = plt.figure(figsize=(12, 7.1), facecolor="white")
    add_text(fig, .96, "What follows a pass or a sprint?", 24, bold=True)
    add_text(fig, .896, "Medium 11v11   ·   Inkling has the ball and attacks right   ·   Direction is measured against the centre of their goal", 11.5)
    cmap = palette(PROB_COLORS, "score-probability")
    norm = Normalize(vmin=0, vmax=60)
    for row, (group, label) in enumerate([(0, "Short pass"), (2, "Sprint held")]):
        for d, name in enumerate(("Toward goal", "Across goal", "Away from goal")):
            ax = fig.add_axes((.052+d*.307, .534-row*.314, .284, .245))
            field(ax, relative[group, d], cmap, norm)
            ax.set_title(name, fontsize=11, loc="left", pad=4, color=MUTED)
        add_text(fig, .835-row*.314, label, 14, bold=True)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([.225, .122, .55, .022]),
                      orientation="horizontal", ticks=[0,10,20,30,40,50,60])
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, length=3, colors=INK)
    fig.text(.5,.065,"Chance Inkling scores within 10 seconds",ha="center",color=INK,fontsize=10)
    fig.text(.5,.025,"Grey cells have fewer than 30 decisions or 5 distinct match seeds.",ha="center",color=MUTED,fontsize=9.5)
    fig.savefig(OUT/"pass-sprint-directions.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    with np.load(OUT/"field-values.npz", allow_pickle=False) as archive:
        value_figure(archive["location"][1])
        direction_figure(archive["relative"][1])
