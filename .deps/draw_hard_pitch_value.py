"""Draw fitted and observed 28-second net goal values on the same pitch grid."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
import numpy as np

from plot_field_values import LENGTH, WIDTH, palette, pitch


DIRECTORY = Path(__file__).resolve().parents[1] / "runs/charts"
INK, SECONDARY = "#17313b", "#526871"


def draw():
    data = json.loads((DIRECTORY / "hard-pitch-value-28s.json").read_text())
    counts = np.asarray(data["totals"])
    shown = np.asarray(data["shown"])
    n = counts[..., 0]
    metrics = [(counts[..., 1] - counts[..., 2]) * 100 / n,
               (counts[..., 3] - counts[..., 4]) * 100 / n]
    cmap = palette(["#9c3f23", "#d68561", "#f0c6b2", "#faf8f0", "#b9ded6", "#62a99e", "#176962"], "pitch")
    cmap.set_bad("#d7dbd9")
    norm = Normalize(-50, 50)
    fig = plt.figure(figsize=(14, 10.8), facecolor="white")
    def label(x, y, content, size, bold=False, color=INK, **kwargs):
        return fig.text(x,y,content,fontsize=size,fontweight="bold" if bold else "normal",
                        ha="left",va="top",color=color,**kwargs)
    label(.051,.966,"Pitch value on Hard",26,True)
    label(.052,.923,"Inkling goals scored minus goals conceded over the next 28 seconds, per 100 positions.",13)
    label(.052,.889,f"{data['matches']} held-out 11v11 matches   ·   {data['states']:,} open-play positions   ·   Inkling attacks right →",
          10.5,color=SECONDARY)
    for side, text in enumerate(("Inkling has the ball","Opponent has the ball")):
        label(.051+side*.476, .829, text, 16, True)
    for row,(row_name,values) in enumerate(zip(("Model estimate","Observed in these matches"),metrics)):
        y = .792 - row*.329
        for side in (0,1):
            x = .051 + side*.476
            label(x,y,row_name,11,True,color=SECONDARY)
            ax = fig.add_axes([x-.006, y-.296, .443, .279])
            grid = np.where(shown[side], values[side], np.nan)
            ax.imshow(grid, extent=(0,LENGTH,WIDTH,0), origin="upper", interpolation="nearest",
                      cmap=cmap, norm=norm, aspect="equal")
            pitch(ax)
            ny,nx = grid.shape
            for j,line in enumerate(grid):
                for i,v in enumerate(line):
                    if not np.isfinite(v):
                        continue
                    c = cmap(norm(v))
                    text_color = "white" if c[0]*.2126 + c[1]*.7152 + c[2]*.0722 < .56 else INK
                    number = int(np.rint(v))
                    ax.text((i+.5)*LENGTH/nx,(j+.5)*WIDTH/ny, f"{number:+d}" if number else "0",
                            ha="center",va="center",fontsize=10.2,fontweight="bold",
                            color=text_color,zorder=5,bbox=dict(boxstyle="round,pad=.09",fc=c,ec="none"))
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),orientation="horizontal",
                        cax=fig.add_axes([.249,.109,.502,.014]),ticks=[-50,-25,0,25,50])
    cbar.outline.set_visible(False)
    cbar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{int(v):+d}" if v else "0"))
    cbar.ax.tick_params(colors=INK,labelsize=10,length=3)
    fig.text(.5,.065,"Net goals per 100 positions   ·   Positive favors Inkling",ha="center",color=INK,fontsize=11)
    fig.text(.5,.034,"Each cell averages the positions observed there. Gray cells had fewer than 20 positions or 5 matches.",
             ha="center",fontsize=10,color=SECONDARY)
    fig.savefig(DIRECTORY/"hard-pitch-value-28s.png",dpi=155,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw()
