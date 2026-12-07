"""Show the full-match win and clean-win rates of the same hard player across successive fixture sets."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from audit_pre_receipt_motion import OUT,SOURCE
from fit_crowded_regain_warning import OUT as STUDY
from match_analysis import score_totals
from match_store import save
from play_closing_motion import OUT as MOTION
from play_early_ground_outlet import OUT as PASS
from play_crowded_warning import read
from qualify_inkling import file_hash

def main(pass_values=False):
    profile=SOURCE/"player";sha=file_hash(profile/"features.json");original=read(STUDY/"selected-hard-results.json")
    assert original["sha256"]==sha and original["games"]==180 and len(original["groups"])==9
    data=[dict(group=j,source="previous 180",**v) for j,v in enumerate(original["groups"],1)]
    for root,title in ((MOTION,"closing-speed comparison"),(PASS,"early-passing comparison")):
        assert (root/"selection.json").is_file()
        design=read(root/"design.json")
        assert design["profiles"][0]==sha
        for j,seeds in enumerate(design["cohorts"]["screen"],1):
            dest=root/f"screen-{j}"/"current";verification=read(dest/"verified-decisions.json")
            assert sorted(r["seed"] for r in verification if r["verified_decisions"]==3001)==seeds
            data.append(dict(group=len(data)+1,source=title,seeds=seeds,**score_totals(read(dest/"summary.json")["scores"])))
    chart_dir=OUT
    if pass_values:
        from audit_pre_receipt_motion import groups
        from qualify_full_time_pass_value import OUT as trial
        from play_coached_full_time_outlets import OUT as coached_trial
        chart_dir=trial
        seen={int(p.stem[6:]) for paths in groups().values() for p in paths}
        seen.update(s for block in data[9:] for s in block["seeds"])
        assert len(seen)==260
        design=read(trial/"design.json")
        tests=[(trial,stage,cohorts,"pass-value comparison") for stage,cohorts in design["cohorts"].items()]
        if (coached_trial/"design.json").is_file():
            tests.append((coached_trial,"confirmation",read(coached_trial/"design.json")["cohorts"]["confirmation"],"coaches' pass confirmation"))
        def started(test):
            folder,stage,_,_=test
            settings=folder/f"{stage}-1"/"current/settings.json"
            return settings.stat().st_mtime if settings.is_file() else float("inf")
        tests.sort(key=started)
        for study,stage,cohorts,title in tests:
            paths=[study/f"{stage}-{j}"/"current" for j in (1,2)]
            if stage=="confirmation" and any(not (p/"verified-decisions.json").is_file() for p in paths):
                continue
            for p,seeds in zip(paths,cohorts,strict=True):
                records=read(p/"verified-decisions.json")
                assert sorted(r["seed"] for r in records if r["verified_decisions"]==3001)==seeds
                assert not seen.intersection(seeds) and file_hash(p/"features.json")==sha
                seen.update(seeds)
                data.append(dict(group=len(data)+1,source=title,seeds=seeds,
                                 **score_totals([r["score"] for r in records])))
    totals={key:sum(r[key] for r in data) for key in original["totals"]};n=sum(totals[k] for k in ("wins","draws","losses"))
    assert n in ((300,340,380) if pass_values else (260,))
    save(chart_dir/"hard-match-series.json",dict(profile=original["player"],sha256=sha,games=n,totals=totals,groups=data))
    fig,ax=plt.subplots(figsize=(9.4,4.7),layout="constrained");fig.patch.set_facecolor("#fcfcf8");ax.set_facecolor("#fcfcf8")
    x=np.arange(20,n+1,20);lines=(("wins","Wins","#125e78"),("clean_wins","Wins with no goals conceded","#a64b23"))
    for key,title,color in lines:
        y=np.asarray([g[key] for g in data])/20
        ax.plot(x,y,"o-",color=color,linewidth=2.25,markersize=5.5,label=title,zorder=4)
    boundary=270 if pass_values else 190
    ax.axvline(boundary,ls="--",lw=1.2,color="#889393")
    ax.text(boundary+2,1.04,f"{n-boundary+10} new fixtures",color="#586566",fontsize=9,ha="left")
    ax.set(ylim=(0,1.12),xlim=(13,n+7),xticks=x,yticks=np.arange(0,1.01,.25),xlabel="Matches played  ·  each point spans 20 fixtures")
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.grid(axis="y",alpha=.18);ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(length=0,pad=6)
    ax.set_title("Inkling’s results against hard opponents",loc="left",fontsize=18,fontweight="bold",pad=18)
    ax.legend(loc="lower left",ncol=2,frameon=False,fontsize=10)
    fig.text(.01,-.045,f"Same selected player throughout  •  {totals['wins']}/{n} wins  •  {totals['clean_wins']}/{n} clean wins. The first 40 fixtures were used during development.",fontsize=9,color="#48575a")
    fig.savefig(chart_dir/"hard-match-series.png",dpi=165,bbox_inches="tight",facecolor=fig.get_facecolor());plt.close(fig)
    print(totals,flush=True)
if __name__=="__main__":
    import sys
    main("--pass-values" in sys.argv)
