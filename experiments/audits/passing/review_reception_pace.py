"""Audit actual control durations, giveaways and goals for the paired full-match pace test."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import median

from audit_pre_receipt_motion import groups, OUT as ARCHIVE
from match_analysis import score_totals
from match_store import load_match, save
from own_half_possessions import own_half_outcomes
from play_crowded_warning import read
from play_reception_pace import OUT
from qualify_full_time_pass_value import OUT as PRIOR
from report_hard_outlet_iteration import differences
from review_loft_concessions import origin
from compare_hard_chance_creation import classify


def historical():
    counts=Counter()
    for group,ps in groups().items():
        for p in ps:
            audit=read(ARCHIVE/group/p.name)
            for e in audit["goals"]:
                at=e["before_control"]["0"]
                counts.update(first_concession_home_giveaway=1,sprint_on=at["sprint"] is True,
                              no_kick=e["recorded_release"] is None,
                              no_kick_sprinting=e["recorded_release"] is None and at["sprint"] is True,
                              no_logged_contact=not e["observed_contacts"])
            for r in audit["receipts"]:
                flag=r["at"]["sprint"]
                action="sprinting" if flag is True else "not_sprinting" if flag is False else "other_controlled_player"
                counts[action]+=1
                counts[action+"_rapid_losses"]+=r["end"]=="theirs" and r["own_ticks"]<5
    return counts


def analyze(path):
    g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    stats=Counter(own_half_outcomes(g));durations=[];first=None
    states=[r["state"] for r in rows]
    frames=[(s["mode"]!="normal",s["score"],*s["possession"],s["ball"][0]) for s in states]
    stats.update(classify(frames,[],[83.6*s["ball"][1] for s in states])["totals"])
    for i,r in enumerate(rows[:-1]):
        s=r["state"]
        if rows[i+1]["state"]["score"][1]>s["score"][1]:
            kind=origin(rows,i+1)["kind"]
            stats["concession_"+kind]+=1
            if first is None:
                first=kind;stats["first_"+kind]+=1
        tag=r.get("reception_pace")
        if not tag:continue
        if tag["phase"]=="next acceleration":
            stats["resume_chosen" if r["reply"]=="r" else "keep_eased_chosen"]+=1
        if r["reply"]!="R":continue
        count=0
        for q in rows[i+1:i+21]:
            z=q["state"]
            if z["active"]!=s["active"] or z["possession"]!=s["possession"] or z["mode"]!="normal":
                stats["possession_or_control_changed_first"]+=1;break
            if "sprint" in z["sticky"]:
                stats["sprint_resumed_in_possession"]+=1;break
            count+=1
        durations.append(count)
    return g["seed"],stats,durations


def main():
    decision=read(OUT/"decision.json")
    past=read(PRIOR/"hard-match-series.json")
    archives={}
    for paths in groups().values():
        for parent in {p.parent for p in paths}:
            verified=read(parent/"verified-decisions.json")
            seeds=sorted(r["seed"] for r in verified if r["verified_decisions"]==3001)
            assert len(seeds)==20
            archives[(seeds[0],seeds[-1])]=(seeds,score_totals([r["score"] for r in verified]))
    for block in past["groups"]:
        if len(block["seeds"])==2:
            seeds,stats=archives[tuple(block["seeds"])]
            assert all(block[k]==v for k,v in stats.items())
            block["seeds"]=seeds
    seen={n for g in past["groups"] for n in g["seeds"]}
    assert len(seen)==past["games"]
    results={};blocks=list(past["groups"])
    for stage in decision["results"]:
        pair=read(OUT/(stage+".json"))
        paths={k:sorted(OUT.glob(stage+"-*/"+k+"/match-*.json")) for k in ("current","pace")}
        metrics={}
        with ProcessPoolExecutor(2) as pool:
            for k,ps in paths.items():
                rows=list(pool.map(analyze,ps));dur=[v for _,_,ds in rows for v in ds]
                count=sum((v for _,v,_ in rows),Counter())
                metrics[k]=dict(stats=count,eased_touch_ticks=dict(Counter(dur)),
                                median_eased_s=median(dur)/10 if dur else None)
        a=[dict(current=r["current"],early_pass=r["pace"]) for r in pair["pairs"]]
        results[stage]=dict(totals=pair["totals"],paired= differences(a),mechanics=metrics,
            first_changed_games=pair["changed_matches"],first_change_windows=pair["first_change_windows"])
        for j in (1,2):
            verified=read(OUT/f"{stage}-{j}"/"current/verified-decisions.json")
            seeds=sorted(v["seed"] for v in verified if v["verified_decisions"]==3001)
            assert len(seeds)==20 and not seen.intersection(seeds)
            seen.update(seeds);blocks.append(dict(group=len(blocks)+1,source="First-touch pace comparison",seeds=seeds,
                                                   **score_totals([r["score"] for r in verified])))
    baseline={k:sum(b[k] for b in blocks) for k in past["totals"]}
    save(OUT/"hard-match-series.json",dict(profile=past["profile"],sha256=past["sha256"],
                                          groups=blocks,games=len(seen),totals=baseline))
    report=dict(historical_180=historical(),baseline_games=len(seen),baseline_totals=baseline,
                groups=results,promoted=decision["promoted"])
    save(OUT/"review.json",report);print(report,flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    series=read(OUT/"hard-match-series.json")
    fig,ax=plt.subplots(figsize=(9.0,4.3),layout="constrained")
    fig.patch.set_facecolor("#fafaf7");ax.set_facecolor("#fafaf7")
    x=[20*g["group"] for g in series["groups"]]
    ax.axvspan(350,x[-1]+5,color="#dfece9",alpha=.65)
    for key,label,color in (("wins","Won","#136477"),("clean_wins","Won without conceding","#b05b26")):
        y=[g[key]/20 for g in series["groups"]]
        ax.plot(x,y,marker="o",ms=4,lw=2,color=color,label=label)
    n=series["games"];tot=series["totals"]
    ax.set_title("Inkling against hard opponents",loc="left",fontweight="bold",fontsize=17,pad=22)
    ax.text(0,1.025,f"{n} matches   ·   {tot['wins']} wins   ·   {tot['clean_wins']} wins without conceding",
            transform=ax.transAxes,fontsize=10,color="#485456")
    ax.set_ylim(0,1.08);ax.set_xlim(15,x[-1]+6)
    ax.set_yticks([0,.25,.5,.75,1.]);ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_xticks(list(range(20,n+1,40)));ax.set_xlabel("Matches played   ·   Each point covers 20 matches")
    ax.grid(axis="y",alpha=.18);ax.spines[["left","top","right"]].set_visible(False);ax.tick_params(length=0)
    ax.legend(frameon=False,ncol=2,loc="lower left",fontsize=10)
    fig.savefig(OUT/"hard-win-rate.png",dpi=160,bbox_inches="tight");plt.close(fig)


if __name__=="__main__":
    import sys
    if "--plot" in sys.argv:plot()
    else:main()
