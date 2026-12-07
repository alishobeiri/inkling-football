"""Plot all comparable full medium-match evaluations and independent qualification blocks."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from textwrap import wrap
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

TZ = ZoneInfo("America/Los_Angeles")
SEEDS = list(range(42,70))


def point(folder, seeds, kind):
    paths = [folder / f"match-{s}.json" for s in seeds]
    if not all(p.is_file() for p in paths):
        return None
    score = []
    for seed,path in zip(seeds,paths):
        # The completed trace is committed after progress has reached full time.
        summary = json.loads((folder/f"progress-{seed}.json").read_text())
        if not summary["finished"] or summary["frame"] != 3001:
            raise ValueError(f"Expected full time for {path}")
        score.append(summary["score"])
    wins = sum(a>b for a,b in score)
    return dict(kind=kind, name=folder.name, path=str(folder), games=len(score), wins=wins,
                draws=sum(a==b for a,b in score), losses=sum(a<b for a,b in score),
                win_rate=wins/len(score), clean_sheets=sum(b==0 for a,b in score),
                clean_wins=sum(a>0 and b==0 for a,b in score),
                goals_for=sum(a for a,b in score), goals_against=sum(b for a,b in score),
                completed=datetime.fromtimestamp(max(p.stat().st_mtime for p in paths),TZ).isoformat())


def collect(root):
    unique = {}
    heldout = []
    manifests=[*root.rglob("settings.json"),*(root.parent/"tinker-imitation").rglob("settings.json")]
    for meta in sorted(manifests):
        folder = meta.parent
        settings = json.loads(meta.read_text())
        if settings["scenario"] != "11_vs_11_stochastic" or settings.get("render"):
            continue
        if folder.name.startswith("qualification-") and (folder/"frozen.json").is_file():
            frozen = json.loads((folder/"frozen.json").read_text())
            seeds = frozen.get("qualification_seeds", frozen.get("seeds"))
            if seeds is None:
                seeds = sorted(int(p.stem.split("-")[-1]) for p in folder.glob("match-*.json"))
            if len(seeds)==10:
                q=point(folder,seeds,"Fresh qualification")
                if q: heldout.append(q)
            continue
        kind = "Pressure controls" if "pressure" in settings.get("features",{}) else "Original controls"
        if "demonstration_scout" in settings.get("features",{}):
            kind="Learned action options"
        p = point(folder, SEEDS, kind)
        if not p: continue
        identity = json.dumps([settings["system_sha256"],settings["view"], settings["interval"],
                               settings.get("features",{}),settings.get("sampler_checkpoint")],sort_keys=True)
        if identity not in unique or p["completed"] < unique[identity]["completed"]:
            unique[identity] = p
    return sorted([*unique.values(),*heldout],key=lambda p:p["completed"])


def fresh_results(benchmark, pilot, confirmation=None):
    design=json.loads((benchmark/"frozen.json").read_text())
    groups=[(benchmark/level,design["seeds"],level,"Difficulty benchmark") for level in design["scenarios"]]
    seeds=json.loads((pilot/"evaluation-design.json").read_text())["evaluation_seeds"]
    groups.extend((pilot/folder,seeds,"medium",name) for folder,name in
                  (("base","Before tuning"),("trained","After tuning")))
    if confirmation and (confirmation / "design.json").is_file():
        seeds = json.loads((confirmation / "design.json").read_text())["seeds"]
        groups.append((confirmation / "baseline", seeds, "medium", "Medium confirmation"))
        groups.extend((p.parent,seeds,"medium","Confirmation follow-up") for p in sorted(confirmation.glob("*/settings.json"))
                      if p.parent.name!="baseline")
        ladder = confirmation.parent.parent/"staged-reliability"
        for result in sorted(ladder.glob("*/*/result.json")):
            frozen = json.loads((result.parent/"frozen.json").read_text())
            groups.append((result.parent,frozen["seeds"],frozen["difficulty"],"20-match test"))
    output=[]
    for folder,seeds,level,kind in groups:
        result=point(folder,seeds,kind)
        if result:
            output.append(dict(result,level=level))
    return output


def draw_history(points,output):
    fig,(dev,fresh)=plt.subplots(2,1,sharex=True,figsize=(11.5,7.4))
    fig.subplots_adjust(left=.095,right=.956,top=.814,bottom=.158,hspace=.38)
    ink="#182f39"
    muted="#4f6673"
    colors={"easy":"#238059","medium":"#31698d","hard":"#af4d2c"}
    fig.text(.095,.923,"Inkling’s win rate over time",fontsize=23,color=ink,weight="bold")
    fig.text(.095,.872,"Full 11v11 matches  ·  Win rate includes draws in the denominator",fontsize=11.5,color=muted)
    development=[p for p in points if p["kind"] in ("Original controls","Pressure controls","Learned action options")]
    times=[datetime.fromisoformat(p["completed"]) for p in development]
    rates=[p["win_rate"] for p in development]
    best=[max(rates[:i+1]) for i in range(len(rates))]
    dev.step(times,best,where="post",color="#61958a",lw=1.5,zorder=1)
    for kind,marker,color,label in [(False,"o","#25776c","Earlier tactics"),(True,"s","#76599c","Learned action options")]:
        chosen=[p for p in development if (p["kind"]=="Learned action options")==kind]
        if chosen:
            dev.scatter([datetime.fromisoformat(p["completed"]) for p in chosen],[p["win_rate"] for p in chosen],
                        s=40,c=color,marker=marker,edgecolor="white",linewidth=.8,zorder=2,label=label)
    dev.legend(loc="lower right",frameon=False,fontsize=8.5)
    peak=best.index(max(best))
    dev.annotate(f"Best  {development[peak]['wins']}/{development[peak]['games']}  ·  {best[peak]:.1%}",
                 (times[peak],best[peak]),xytext=(-10,10),textcoords="offset points",
                 ha="right",fontsize=9.5,weight="bold",color="#245e56")
    dev.set_title("Prompt development  ·  Same 28 medium matches per point",loc="left",color=ink,fontsize=11,weight="bold")
    fresh.set_title("Separate match sets  ·  Labels show wins / matches",loc="left",color=ink,fontsize=11,weight="bold")
    paired=[p for p in points if p["kind"] in ("Before tuning","After tuning")]
    if len(paired)==2:
        fresh.plot([datetime.fromisoformat(p["completed"]) for p in paired],[p["win_rate"] for p in paired],
                   color="#869aa8",ls="--",lw=1,zorder=1)
    last_fresh_test = None
    for p in points:
        kind=p["kind"]
        if kind in ("Original controls","Pressure controls","Learned action options"):
            continue
        level=p.get("level","medium")
        stamp=datetime.fromisoformat(p["completed"])
        rate=p["win_rate"]
        marker={"Difficulty benchmark":"o","Fresh qualification":"D","Before tuning":"s","After tuning":"s",
                "Medium confirmation":"^","Confirmation follow-up":"^","20-match test":"D"}[kind]
        color=colors[level]
        fresh.scatter(stamp,rate,c=color,edgecolor="white",lw=1,s=76,marker=marker,zorder=3)
        if kind=="Confirmation follow-up" and p["name"]!="demonstration-estimates":
            continue
        title="Medium test" if kind=="Fresh qualification" else level.title() if kind=="Difficulty benchmark" else kind
        # The difficulty benchmark's medium and easy points finish a few minutes apart.
        dx,dy,align=(0,11,"center")
        if kind=="Fresh qualification":
            dx,dy,align=0,-16,"center"
        elif kind=="Difficulty benchmark" and level=="easy":
            dx,dy,align=-7,1,"right"
        elif kind=="Difficulty benchmark" and level=="medium":
            dx,dy,align=-6,1,"right"
        elif kind=="Medium confirmation":
            dx,dy,align=5,10,"left"
        elif kind=="20-match test":
            title="Fresh test"
            close_to_previous=last_fresh_test is not None and (stamp-last_fresh_test).total_seconds()<1200
            dx,dy,align=(-3,9,"right") if rate>.9 and not close_to_previous else (-2,-20,"right")
            last_fresh_test=stamp
        elif kind=="Before tuning":
            dx,dy,align=0,12,"center"
        elif kind=="After tuning":
            dx,dy,align=0,-17 if rate>.2 else 12,"center"
        elif kind=="Confirmation follow-up":
            title="Ranked options";dx,dy,align=-5,6,"right"
        fresh.annotate(f"{title}  {p['wins']}/{p['games']}",(stamp,rate),xytext=(dx,dy),
                       textcoords="offset points",fontsize=8.4,ha=align,weight="medium",color=color,
                       annotation_clip=False)
    for ax in (dev,fresh):
        ax.set_ylim(-.08,1.12)
        ax.set_yticks([0,.25,.5,.75,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="y",color="#dfe7e9",lw=.75)
        ax.tick_params(length=0,pad=7,colors=muted,labelsize=9)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
    fresh.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4,maxticks=12,tz=TZ))
    fresh.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M",tz=TZ))
    date=datetime.fromisoformat(points[-1]["completed"])
    fresh.set_xlabel(date.strftime("Evaluation completion time  ·  %b %d, %Y  ·  Pacific time"),labelpad=10,fontsize=10,color=muted)
    fig.text(.095,.062,"Top line shows the best development result so far. The three difficulty dots use one frozen policy and the same 20 seeds.",
             fontsize=9,color=muted)
    fig.text(.095,.032,"Diamonds show qualification tests. Triangles compare policies on the same 32 medium seeds. Squares show the fine-tuning pilot.",
             fontsize=9,color=muted)
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


def draw_fresh_tests(ladder, output):
    points = []
    for path in sorted((ladder/"medium").glob("*/result.json")):
        frozen = json.loads((path.parent/"frozen.json").read_text())
        result = point(path.parent, frozen["seeds"], "Fresh medium")
        if result:
            result["source"] = Path(frozen["source"])
            points.append(result)
    if not points:
        raise ValueError("No completed fresh medium tests")
    names = {"cover-with-help":"Second defender presses","protect-first-goal":"Protect a lead",
             "defense-full":"Read recent movement in defense",
             "effects":"Rank distinct control effects",
             "scout-corrected-goal-search":"Goal-tuned scout","first-touch-wide-clearance":"Turn toward the wing"}
    labels={("opponent-pass-forecast","nearest"):"Cover nearby receiver",
            ("opponent-pass-forecast","learned"):"Mark predicted receiver",
            ("kick-memory","learned"):"Remember the last kick",
            ("spatial-scout","frozen"):"Read all 22 players",
            ("concession-risk","frozen"):"Use field detail in danger",
            ("ground-reception-coaching","coached"):"Prepare the first touch",
            ("live","counterpress"):"Press after a turnover"}
    for p in points:
        source=p["source"]
        if source.parts[-3:] == ("hosted-receiver","goals-confirmation","receiver"):
            p["label"] = "Give the receiver a second outlet"
        elif source.parts[-3:] == ("direction-decisions","confirmation","hold"):
            p["label"] = "Keep the pass aimed at an open outlet"
        elif source.parts[-3:] == ("whole-pitch-retention","confirmation","retain"):
            p["label"] = "Choose the safer pass duration"
        elif source.parts[-3:] == ("full-matches","confirmation","gauge") and "kick-duration" in source.parts:
            p["label"] = "Adjust defensive pass duration"
        elif source.parts[-3:] == ("paired-qualified-tactics","confirmation","offside"):
            p["label"] = "Carry when the receiver is offside"
        elif source.parts[-4:] == ("pass-length","adapter","matches","trained"):
            p["label"] = "Fine-tune passing choices"
        elif source.parts[-3:] == ("long-free-kick","confirmation","meet"):
            p["label"] = "Meet long free kicks"
        elif source.parts[-3:] == ("displayed-only","matches","fable"):
            p["label"] = "Fable on defensive switches"
        elif source.parents[1].name == "onside-passing":
            p["label"] = "Find an onside pass" if source.name=="outlet" else "Carry past an offside run"
        elif source.parts[-3:] == ("switch-of-play","confirmation","inside"):
            p["label"] = "Play inside from the wing"
        elif source.parts[-3:] == ("target-distance","confirmation","reach"):
            p["label"] = "Switch to a nearby defender"
        elif source.parts[-3:] == ("terse-marking","confirmation","neutral_usual"):
            p["label"] = "Simplify defensive choices"
        elif source.parts[-3:] == ("back-pass-only","confirmation","backpass"):
            p["label"] = "Press an opponent's back pass"
        elif source.parts[-3:] == ("back-pass-only","confirmation","backpass_screen"):
            p["label"] = "Screen the outlet on a back pass"
        elif source.parents[1].name=="circulation" and source.parent.name=="confirmation":
            p["label"] = {"draw":"Draw pressure before passing","coast":"Slow down in build-up",
                          "settle":"Slow down and release the pass"}.get(source.name,"Circulate the ball")
        elif source.parts[-2:] == ("first-pressure","pressure"):
            p["label"] = "Press after switching"
        elif source.parts[-3:] == ("ahead-of-ball","confirmation","one-two"):
            p["label"] = "Return to a runner ahead"
        elif source.parts[-4:-1] == ("opponent-goal-kicks","full-matches","confirmation"):
            p["label"] = "Meet their goal kick" if source.name=="meet" else "Cover the second ball"
        elif source.parts[-4:-1] == ("pass-counter-risk","full-matches","confirmation"):
            p["label"] = "Turn to a safer outlet" if source.name=="outlet" else "Change the pass"
        elif source.parts[-4:-1] == ("anticipate-shot","full-matches","confirmation"):
            p["label"] = "Close the shooting lane" if source.name=="block" else "Press before the shot"
        elif source.parts[-4:-1] == ("third-player-outlet","full-matches","confirmation"):
            p["label"] = "Find the third player"
        elif source.parts[-3:] == ("intercept-running-ball","confirmation","meet"):
            p["label"] = "Step into forward passes"
        else:
            p["label"]=labels.get((source.parent.name,source.name),names.get(source.name,source.name.replace("-"," ").capitalize()))
    fig,(rates,goals) = plt.subplots(2,1,sharex=True,figsize=(max(9.2,len(points)*2.05),6.7))
    fig.subplots_adjust(left=.10,right=.96,top=.81,bottom=.22,hspace=.51)
    fig.suptitle("Inkling’s fresh medium tests over time", x=.065, y=.965, ha="left",
                 fontsize=20, color="#17313d", weight="bold")
    fig.text(.065,.885,"Each frozen policy played a different set of 20 previously unused full 11v11 matches.",
             fontsize=10.5, color="#4f6673")
    for ax,columns,names_in_legend,colors in (
        (rates,("wins","clean_wins"),("All wins","Wins without conceding"),("#385f90","#81709c")),
        (goals,("goals_for","goals_against"),("Scored","Conceded"),("#267b72","#aa573c"))):
        for offset,field,name,color in zip((-.17,.17),columns,names_in_legend,colors):
            values = [p[field]/p["games"] if ax is rates else p[field] for p in points]
            bars = ax.bar([i+offset for i in range(len(points))], values, width=.31, label=name,color=color)
            labels = [f"{p[field]}/{p['games']}" if ax is rates else str(p[field]) for p in points]
            ax.bar_label(bars, labels=labels, fontsize=9.5, padding=3, color="#283d48")
        ax.grid(axis="y",color="#e1e8ea",linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelcolor="#4f6673",pad=5)
        ax.legend(loc="lower right",bbox_to_anchor=(1,1),ncol=2,frameon=False,fontsize=9)
    rates.set_ylim(0,1.22)
    rates.set_yticks([0,.25,.5,.75,1])
    rates.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    rates.set_title("Win rate",loc="left",fontsize=12,weight="bold")
    goals.set_ylim(0,max(p["goals_for"] for p in points)*1.23)
    goals.set_title("Total goals",loc="left",fontsize=12,weight="bold")
    wrapped = [wrap(p["label"], width=17) for p in points]
    line_count = max(len(lines) for lines in wrapped)
    captions = []
    for p, lines in zip(points, wrapped):
        stamp = datetime.fromisoformat(p["completed"]).strftime("%b %d · %H:%M")
        captions.append("\n".join(lines + [""] * (line_count - len(lines)) + [stamp]))
    goals.set_xticks(range(len(points)), captions)
    goals.set_xlabel("Test completion time, Pacific", fontsize=9.5, labelpad=8, color="#4f6673")
    fig.text(.07,.025,"Results include the action suggestions shown to Inkling. Some prompts name a preferred button.",
             fontsize=9,color="#4f6673")
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


def draw(points, output, benchmark=None):
    if benchmark:
        fig,(ax,levels)=plt.subplots(2,1,sharex=True,figsize=(11.6,7.3),
                                     gridspec_kw={"height_ratios":[3.5,1],"hspace":.25})
        fig.subplots_adjust(left=.10,right=.967,top=.81,bottom=.17)
    else:
        fig,ax=plt.subplots(figsize=(11.6,5.65))
        fig.subplots_adjust(left=.078,right=.967,top=.78,bottom=.205)
    fig.patch.set_facecolor("white")
    ink="#142c35";muted="#4e6370"
    fig.text(.078,.936,"Inkling’s win rate over time",fontsize=23,fontweight="bold",color=ink)
    fig.text(.078,.870,"Full 11v11 matches against the medium CPU",fontsize=12.5,color=muted)
    colors={"Original controls":"#566d8d","Pressure controls":"#147b76","Learned action options":"#76599c","Fresh qualification":"#b14a1c"}
    dev=[p for p in points if p["kind"]!="Fresh qualification"]
    dates=[datetime.fromisoformat(p["completed"]) for p in dev]
    rates=[p["win_rate"] for p in dev]
    best=[]; high=0
    for y in rates:
        high=max(high,y);best.append(high)
    ax.step(dates,best,where="post",lw=1.45,color="#52776d",alpha=.63,zorder=1)
    for kind,color in colors.items():
        subset=[p for p in points if p["kind"]==kind]
        ax.scatter([datetime.fromisoformat(p["completed"]) for p in subset],[p["win_rate"] for p in subset],
                   c=color,s=88 if kind=="Fresh qualification" else 44,marker="D" if kind=="Fresh qualification" else "o",
                   edgecolors="white",linewidths=.95,zorder=4)
    top=next(p for p in dev if p["win_rate"]==max(best))
    ax.annotate(f"Best development result  {top['wins']}/{top['games']}",
                (datetime.fromisoformat(top["completed"]),top["win_rate"]),xytext=(-4,18),
                textcoords="offset points",ha="right",fontsize=10,color="#236456",fontweight="bold",
                arrowprops=dict(arrowstyle="-",color="#7e9c92",lw=1))
    for p in points:
        if p["kind"]=="Fresh qualification":
            ax.annotate(f"{p['wins']}/{p['games']}",(datetime.fromisoformat(p["completed"]),p["win_rate"]),
                        xytext=(0,-17),textcoords="offset points",ha="center",color=colors[p["kind"]],fontsize=9)
    ax.set_ylim(-.025,1.055)
    ax.set_yticks([0,.2,.4,.6,.8,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5,maxticks=8,tz=TZ))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M",tz=TZ))
    ax.tick_params(length=0,pad=7,labelsize=9,colors=muted)
    ax.grid(axis="y",color="#dde6e8",lw=.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    date=datetime.fromisoformat(points[-1]["completed"])
    time_axis = ax
    if benchmark:
        time_axis=levels
        levels.set_title("Opponent difficulty at completion",loc="left",fontsize=11,fontweight="bold",color=ink,pad=10)
        levels.set_yticks([0,1,2],["Easy  0.05","Medium  0.60","Hard  0.95"])
        levels.set_ylim(-.45,2.5)
        levels.tick_params(length=0,pad=8,labelsize=9,colors=muted)
        levels.grid(axis="y",color="#e1e7e9")
        levels.set_axisbelow(True)
        for spine in levels.spines.values():spine.set_visible(False)
        levels.scatter([datetime.fromisoformat(p["completed"]) for p in points],[1]*len(points),
                       marker="|",s=70,color="#81949e",linewidths=1.15)
        for position,level,color in [(0,"easy","#28875c"),(1,"medium","#35738b"),(2,"hard","#b05c38")]:
            folder=benchmark/level
            paths=sorted(folder.glob("match-*.json"))
            dates=[datetime.fromtimestamp(p.stat().st_mtime,TZ) for p in paths]
            levels.scatter(dates,[position]*len(dates),marker="|",s=120,color=color,linewidths=1.6)
    time_axis.set_xlabel(date.strftime("Experiment completion time  ·  %b %d, %Y  ·  Pacific time"),fontsize=10,color=muted,labelpad=10)
    handles=[Line2D([],[],marker="o",ls="",color=colors["Original controls"],label="19 controls · 28 games"),
             Line2D([],[],marker="o",ls="",color=colors["Pressure controls"],label="With pressure controls · 28 games"),
             Line2D([],[],marker="D",ls="",color=colors["Fresh qualification"],label="Fresh qualification · 10 games")]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.073,.84),ncol=3,frameon=False,
               fontsize=9,handlelength=1,columnspacing=1.3,handletextpad=.5)
    fig.text(.078,.070 if benchmark else .052,"Each circle uses the same 28 development seeds. The step line tracks the best observed development win rate.",
             fontsize=9,color=muted)
    footer = ("Gray ticks mark historical medium evaluations. Colored ticks mark individual games in the difficulty benchmark."
              if benchmark else "Win rate includes draws in the denominator. Only completed cohorts appear.")
    fig.text(.078,.035 if benchmark else .020,footer,fontsize=9,color=muted)
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--difficulty", type=Path, help="Include the opponent level over time from this frozen benchmark")
    parser.add_argument("--pilot",type=Path,help="Show development and fresh results, including the paired fine-tuning pilot")
    parser.add_argument("--fresh-tests-only",action="store_true",help="Plot all completed fresh medium tests from the staged ladder")
    args=parser.parse_args()
    if args.fresh_tests_only:
        draw_fresh_tests(args.root,args.output)
        raise SystemExit(0)
    data=collect(args.root)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.pilot:
        if not args.difficulty:
            parser.error("--pilot requires --difficulty")
        data=sorted(data+fresh_results(args.difficulty,args.pilot,args.root/"medium-confirmation"),key=lambda p:p["completed"])
        draw_history(data,args.output)
    else:
        draw(data,args.output,args.difficulty)
    args.output.with_suffix(".json").write_text(json.dumps(data,indent=2)+"\n")
    print(f"{len(data)} completed evaluations")
