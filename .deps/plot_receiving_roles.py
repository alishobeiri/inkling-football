"""Draw six pitch maps from the native pass-reception audit."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle, Rectangle


def draw(data, output, individual=False):
    if individual:
        ids = [0,3,4,5,6,7,8,9,10,1,2]
        names = {"GK":"Goalkeeper", "CB":"Centre-back", "LB":"Left-back", "RB":"Right-back",
                 "CM":"Central midfield", "LM":"Left midfield", "RM":"Right midfield", "CF":"Centre-forward"}
        titles = [f"#{n}  {names.get(data['shirt_roles'][str(n)],data['shirt_roles'][str(n)])}" for n in ids]
        groups = {(r["shirt"], r["ix"], r["iy"]): r for r in data["players"]}
    else:
        ids = ("keeper", "centre back", "fullback", "central midfield", "wide midfield", "forward")
        titles = ("Goalkeeper", "Centre-backs", "Fullbacks", "Central midfielders", "Wide midfielders", "Forwards")
        groups = {(r["role"], r["ix"], r["iy"]): r for r in data["cells"]}
    colors = LinearSegmentedColormap.from_list("goals", ["#b75534", "#faeee3", "#d1e8e0", "#238374", "#034f52"])
    norm = Normalize(-35, 85, clip=True)
    bg = "#fcfbf8"
    fig, axes = plt.subplots(3 if individual else 2, 4 if individual else 3, figsize=(14.6,10) if individual else (12.8,7.5), facecolor=bg)
    fig.subplots_adjust(left=.045, right=.97, top=.80, bottom=.16 if individual else .20, hspace=.38, wspace=.10)
    title = "Pass value after receipt, by player" if individual else "Where a completed pass leaves Inkling"
    fig.text(.046, .944, title, fontsize=24, weight="bold", color="#163635")
    total = data["counts"]["received"]
    fig.text(.046, .895, f"{total:,} open-play receptions in {data['matches']} medium matches   ·   Inkling attacks to the right →",
             fontsize=12, color="#3c5353")
    fig.text(.046, .851, "Each cell shows goals scored minus goals conceded over the next 30 seconds, per 100 receptions.",
             fontsize=11, color="#3c5353")
    xs, ys = (-54.4, -18.1, 18.1, 54.4), (-34, -11, 11, 34)
    for ax, role, title in zip(axes.ravel(), ids, titles):
        ax.set_aspect("equal")
        ax.set_xlim(-55, 55)
        ax.set_ylim(34.5, -34.5)
        ax.set_axis_off()
        ax.set_title(title, loc="left", fontsize=13, color="#163635", weight="bold", pad=5)
        for ix in range(3):
            for iy in range(3):
                item = groups.get((role, ix, iy), {})
                n = item.get("receipts", 0)
                usable = n >= 20 and item["matches"] >= 8
                value = 100*(item["scored"]-item["conceded"])/n if n else 0
                face = colors(norm(value)) if usable else "#eeeee9"
                x0, y0 = xs[ix], ys[iy]
                ax.add_patch(Rectangle((x0, y0), xs[ix+1]-x0, ys[iy+1]-y0,
                                       facecolor=face, edgecolor=bg, linewidth=1.2))
                x, y = (x0+xs[ix+1])/2, (y0+ys[iy+1])/2
                if usable:
                    ink = "white" if value > 50 or value < -23 else "#122d30"
                    ax.text(x, y-2.5, f"{value:+.0f}", ha="center", va="center", color=ink, fontsize=14, weight="bold")
                    ax.text(x, y+4, f"n={n}", ha="center", va="center", color=ink, fontsize=8)
                else:
                    ax.text(x, y, f"n={n}", ha="center", va="center", color="#6c716f", fontsize=8)
        line = dict(edgecolor="#254745", linewidth=.75, fill=False, alpha=.42)
        ax.add_patch(Rectangle((-54.4,-34),108.8,68,**line))
        for x in (-54.4, 37.9):
            ax.add_patch(Rectangle((x,-20.2),16.5,40.4,**line))
        ax.plot([0,0],[-34,34], color="#254745", linewidth=.7, alpha=.22)
        ax.add_patch(Circle((0,0),9.15,**line))
    for ax in axes.ravel()[len(ids):]:
        ax.set_axis_off()
    legend = fig.add_axes((.046, .108, .26, .018))
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=colors), cax=legend, orientation="horizontal",
                       ticks=(-35,0,40,85), extend="both")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9, length=0, colors="#354d4b")
    fig.text(.345,.113,"Grey cells have fewer than 20 receptions or fewer than 8 matches.",fontsize=10,color="#3c5353")
    fig.text(.046,.040,"A single goal can follow several receptions. This map starts at receipt. The pass-ranking test includes interceptions.",
             fontsize=9,color="#3c5353")
    fig.savefig(output, dpi=160, facecolor=bg)
    plt.close(fig)


if __name__ == "__main__":
    draw(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), "--players" in sys.argv[3:])
