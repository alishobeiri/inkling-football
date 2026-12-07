"""Plot attack and defense from the same completed full-match cohort."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(source, output):
    data = json.loads(source.read_text())
    policies = data["policies"]
    frontier = sorted((p for p in policies if p["path"] in data["goal_trade_off_frontier"]),
                      key=lambda p:p["scored_per_match"])
    fig, ax = plt.subplots(figsize=(9.2,5.6))
    fig.subplots_adjust(left=.12,right=.69,top=.82,bottom=.18)
    ink = "#17313d"
    fig.suptitle("Goals scored and conceded by Inkling",x=.12,y=.955,ha="left",
                 fontsize=21,weight="bold",color=ink)
    fig.text(.12,.86,f"{len(policies)} frozen tactics on the same {data['games_per_policy']} full medium matches",
             fontsize=11,color="#536973")
    ax.scatter([p["scored_per_match"] for p in policies],[p["conceded_per_match"] for p in policies],
               color="#91a2ae",s=31,zorder=2)
    ax.plot([p["scored_per_match"] for p in frontier],[p["conceded_per_match"] for p in frontier],
            color="#248278",ls=":",lw=1.4)
    for i,p in enumerate(frontier,1):
        x,y = p["scored_per_match"],p["conceded_per_match"]
        ax.scatter(x,y,s=190,facecolor="#146a64",edgecolor="white",lw=1,zorder=3)
        ax.text(x,y,str(i),ha="center",va="center",color="white",fontsize=8,weight="bold",zorder=4)
        path = Path(p["path"])
        label = {"defender-switch/early":"Switch defender early",
                 "transition-defense/cover-with-help":"Second defender presses",
                 "pressure-replays/nearby-cover":"Hand off the press",
                 "goal-balance/forward-pass-review":"Late forward pass",
                 "scout-corrected/all":"Inkling with ranked options",
                 "scout-corrected/keeper-outlet":"Ranked options + keeper outlets"}.get(
                     f"{path.parent.name}/{path.name}",path.name.replace("-"," ").capitalize())
        fig.text(.72,.73-.052*(i-1),f"{i}.  {label}",fontsize=9.5,color=ink)
    fig.text(.72,.79,"Attack–defense trade-offs",fontsize=11,color=ink,weight="bold")
    ax.invert_yaxis()
    ax.margins(.13,.14)
    ax.set_xlabel("Goals scored per match  (more →)",labelpad=10)
    ax.set_ylabel("Goals conceded per match  (fewer ↑)",labelpad=10)
    ax.grid(color="#e3e9e9",lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    for s in ("bottom","left"):
        ax.spines[s].set_color("#b4c2c4")
    fig.text(.12,.04,"Moving up and to the right improves both goal rates.",fontsize=9,color="#536973")
    fig.savefig(output,dpi=170,facecolor="white")
    plt.close(fig)


def plot_matched(source,output):
    data=json.loads(source.read_text())
    rows={r["policy"]:r for r in [data["reference"],*data["hosted_inkling"]]}
    panels=[("runs/tinker-football/base","Original tactics"),
            ("runs/tinker-imitation/scout-corrected/attack","Ranked options in attack"),
            ("runs/tinker-imitation/scout-corrected/defense","Ranked options in defense"),
            ("runs/tinker-imitation/scout-corrected/all","Ranked options throughout"),
            ("runs/tinker-imitation/scout-corrected/keeper-outlet","Ranked options + keeper outlets"),
            ("runs/tinker-imitation/scout-corrected/coached-keeper","Ranked options + coached keeper"),
            ("runs/tinker-imitation/scout-corrected/protect-first-goal","Defensive tactics when ahead"),
            ("runs/tinker-imitation/scout-corrected/protect-with-coached-keeper","Protect lead + coached keeper"),
            ("runs/tinker-imitation/scout-corrected-goal-search","Options tuned on goal difference"),
            ("runs/tinker-imitation/scout-corrected-goal-search/protect-with-coached-keeper","Goal-tuned options + protect lead"),
            ("runs/tinker-imitation/unordered-corrected/untuned","Unranked options, before tuning"),
            ("runs/tinker-imitation/unordered-corrected/trained","Fine-tuned, unranked options"),
            ("runs/tinker-imitation/field-bearings-512/trained","Fine-tuned, field geometry only")]
    samples=[(rows[key],name) for key,name in panels if key in rows]
    fig,axes=plt.subplots(1,2,sharey=True,figsize=(9.6,2.4+.45*len(samples)))
    fig.subplots_adjust(left=.32,right=.96,top=.74,bottom=.12,wspace=.24)
    fig.suptitle("Can Inkling score more and concede less?",x=.04,y=.965,
                 ha="left",weight="bold",color="#17313d",fontsize=18)
    fig.text(.04,.865,f"Goals per match on the same {len(data['seeds'])} full medium games",
             fontsize=10,color="#536973")
    for ax,field,title,color in zip(axes,("scored_per_match","conceded_per_match"),
                                    ("Scored   ·   higher is better","Conceded   ·   lower is better"),
                                    ("#177269","#a05036")):
        values=[row[field] for row,_ in samples]
        ax.barh(range(len(values)),values,color=color,height=.54)
        for i,value in enumerate(values):
            ax.text(value+max(values)*.025,i,f"{value:.2f}",va="center",fontsize=9,color="#17313d")
        ax.set_xlim(0,max(values)*1.24)
        ax.set_title(title,loc="left",fontsize=11,color=color)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b4c2c4")
        ax.tick_params(length=0,pad=6,labelcolor="#364f5c")
        ax.grid(axis="x",alpha=.15)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(samples)),[name for _,name in samples])
    axes[0].invert_yaxis()
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


def plot_confirmation(source, output):
    from plot_win_rate import point

    seeds = json.loads(source.read_text())["seeds"]
    names = {
        "baseline": "Original tactics",
        "nearby-cover": "Hand off the press",
        "open-lane-sprint": "Sprint into space",
        "high-press": "High press",
        "cover-with-help": "Second defender presses",
        "demonstration-estimates": "Scout ranks every action",
        "coached-keeper": "Scout + coached keeper",
        "protect-first-goal": "Protect a lead",
        "goal-tuned-estimates": "Goal-tuned scout",
    }
    policies = []
    for folder in sorted(source.parent.glob("*/settings.json")):
        result = point(folder.parent, seeds, "Medium confirmation")
        if result:
            label = names.get(folder.parent.name, folder.parent.name.replace("-", " ").capitalize())
            policies.append((label, result))
    policies.sort(key=lambda item: (item[1]["name"] != "baseline", item[1]["completed"]))
    games = len(seeds)
    fig, (goals, wins) = plt.subplots(1, 2, sharey=True, figsize=(11, 3 + .55 * len(policies)))
    fig.subplots_adjust(left=.255, right=.96, top=.78, bottom=.20, wspace=.25)
    fig.suptitle("How often does Inkling win without conceding?", x=.045, y=.97,
                 ha="left", weight="bold", fontsize=20, color="#17313d")
    fig.text(.045, .86, f"Same {games} full 11v11 medium matches per policy", color="#4f6673", fontsize=11)
    for ax, columns, labels, colors, limits in (
        (goals, ("goals_for", "goals_against"), ("Scored", "Conceded"), ("#267b72", "#aa573c"), None),
        (wins, ("wins", "clean_wins"), ("All wins", "Wins without conceding"), ("#385f90", "#81709c"), games),
    ):
        largest = max(row[key] for _, row in policies for key in columns)
        for offset, key, label, color in zip((-.17,.17), columns, labels, colors):
            values = [row[key] for _, row in policies]
            ypos = [i+offset for i in range(len(values))]
            ax.barh(ypos, values, .27, color=color, label=label)
            for y, value in zip(ypos, values):
                ax.text(value + largest * .015, y, str(value), va="center", fontsize=9, color=color)
        ax.set_xlim(0, max(limits or largest, largest) * 1.10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8ea", linewidth=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor="#364f5c")
        ax.legend(loc="upper left", bbox_to_anchor=(0,-.14), frameon=False, ncol=2, fontsize=9)
    goals.set_title("Total goals", fontsize=12, loc="left", weight="bold")
    wins.set_title(f"Matches won out of {games}", fontsize=12, loc="left", weight="bold")
    goals.set_yticks(range(len(policies)), [label for label,_ in policies])
    goals.invert_yaxis()
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def plot_fine_tuning(source, output):
    data = json.loads(source.read_text())
    rows = [data["policies"][k] for k in ("untuned","trained")]
    colors = ["#a3aeba","#186e68"]
    fig, axes = plt.subplots(1,2,figsize=(9.2,4.7))
    fig.subplots_adjust(left=.08, right=.97, top=.71, bottom=.17, wspace=.26)
    fig.suptitle("What fine-tuning changed for Inkling",x=.065,y=.965,ha="left",
                 fontsize=20,weight="bold",color="#17313d")
    fig.text(.065,.84,f"Same {data['matches']} full {data['difficulty']} matches and the same two action options in fixed order.",
             fontsize=10.5,color="#4f6673")
    for ax, fields, names, title in ((axes[0],("wins","clean_wins"),("Wins","Clean wins"),"Match outcomes"),
                                     (axes[1],("goals_for","goals_against"),("Scored","Conceded"),"Total goals")):
        for i,(r,offset,label) in enumerate(zip(rows,(-.18,.18),("Untuned","Fine-tuned"))):
            bars=ax.bar([offset,1+offset],[r[k] for k in fields],.32,color=colors[i],label=label)
            ax.bar_label(bars,padding=3,fontsize=11,color="#17313d")
        ax.set_xticks([0,1],names)
        ax.set_ylim(0,(data["matches"] if ax is axes[0] else max(r[k] for r in rows for k in fields))*1.18)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelcolor="#49616d")
        ax.grid(axis="y",color="#e1e8ea",linewidth=.8)
        ax.set_axisbelow(True)
        ax.set_title(title,loc="left",fontsize=12,weight="bold",color="#17313d")
    axes[1].legend(loc="lower right",bbox_to_anchor=(1,-.30),ncol=2,frameon=False,fontsize=9)
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


def plot_qualification(source, output):
    from matplotlib.ticker import MaxNLocator
    result = json.loads(source.read_text())
    scores = result["scores"]
    count = len(scores)
    games = list(range(1,count+1))
    level = json.loads((source.parent/"frozen.json").read_text())["difficulty"]
    fig, ax = plt.subplots(figsize=(10.2,4.1))
    fig.subplots_adjust(left=.075, right=.976, top=.71, bottom=.20)
    fig.suptitle(f"{result['wins']} wins in {count} fresh {level} matches", x=.06, y=.96, ha="left",
                 color="#17313d", fontsize=20, weight="bold")
    fig.text(.06,.80,f"{result['goals_for']} goals scored    ·    {result['goals_against']} conceded    ·    "
             f"{result['clean_wins']} wins without conceding", fontsize=11, color="#49616d")
    for offset, side, name, color in ((-.18,0,"Scored","#267b72"),(.18,1,"Conceded","#aa573c")):
        ax.bar([g+offset for g in games], [v[side] for v in scores], width=.33, label=name, color=color)
    ax.set_xticks(games)
    ax.set_xlim(.45,count+.55)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Goals", color="#49616d")
    ax.set_xlabel("Match in frozen test order", color="#49616d", labelpad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e8ea", linewidth=.7)
    ax.tick_params(length=0, labelcolor="#3e555f")
    ax.spines[:].set_visible(False)
    ax.legend(loc="upper right",frameon=False,ncol=2,fontsize=9)
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--imitation",action="store_true",help="Compare goal rates on the fixed 20-match panel")
    mode.add_argument("--confirmation",action="store_true",help="Compare goals and clean wins on the confirmation panel")
    mode.add_argument("--qualification",action="store_true",help="Plot each full-time score in a fresh qualification")
    mode.add_argument("--fine-tuning",action="store_true",help="Compare the same policy context before and after fine-tuning")
    args = p.parse_args()
    render = plot_fine_tuning if args.fine_tuning else plot_qualification if args.qualification else plot_confirmation if args.confirmation else plot_matched if args.imitation else plot
    render(args.report,args.output)
