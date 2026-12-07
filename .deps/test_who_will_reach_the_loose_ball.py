"""Score a race-aware switch decision on matched live continuations and native timing replays."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature
from match_store import save
from measure_how_early_to_switch_on_a_loose_ball import OUT as TIMING
from play_defensive_context_through_full_time import study
from read_the_race_before_switching import SYSTEM, choose_switch
from replay_box_entry_choices import fixtures
from switch_when_the_ball_bypasses_the_forward import distances
from test_counterattack_outlet_context import cached_player
from trace_the_sprint_players_matches import load, trace_path


OUT=TIMING/"read-the-race"


def observations(group,paths):
    source=study("switch-for-loose-ball"+("-archive" if group=="archived" else ""))/"first-switch-outcomes.json"
    paired={e["seed"]:e for e in read(source)["records"]}
    records=[]
    for p in paths:
        seed=int(p.stem[6:])
        match=read(TIMING/group/p.name)
        events=[e for e in match["events"] if e["delay"] is not None]
        if not events and seed not in paired:
            continue
        src=trace_path(group,p)
        check(match["trace"]==signature(src),"Timing events and ball trajectory differ")
        trace=load(src)
        def case(label,t,a,b):
            s=trace["states"][t]
            cue=distances(s)
            check(s["possession"][0]<0 and cue is not None,"Not an eligible loose-ball race")
            return dict(sample=label,seed=seed,tick=t,state=s,cue=cue,
                        key=trace["tape"][t],usual=a,switched=b)
        if seed in paired:
            e=paired[seed]
            records.append(case("live",e["tick"],e["usual"],e["switched"]))
        for e in events:
            # Only the fourth input can change. Both arms use the same preceding three controls.
            records.append(case("recorded follow-up",e["tick"]+3,e["arms"]["usual"],e["arms"]["wait"]))
    return source,records


def grade(group,paths):
    source,rows=observations(group,paths)
    cache=cached_player(paths[0].parent)
    def ask(row):
        def choose(pair):
            return cache.choose(pair[1]["content"],pair[0]["content"])
        selected,votes=choose_switch(row["state"],row["cue"],row["key"],choose)
        return dict(sample=row["sample"],seed=row["seed"],tick=row["tick"],usual=row["usual"],
                    switched=row["switched"],selected="switched" if selected=="w" else "usual",votes=votes)
    try:
        with ThreadPoolExecutor(3) as pool:
            decisions=list(pool.map(ask,rows))
    finally:
        cache.db.close()
        for c in cache.specialists.values():
            c.db.close()
    totals={}
    for name in ("live","recorded follow-up"):
        cases=[r for r in decisions if r["sample"]==name]
        arms={}
        for key in ("usual","switched","selected"):
            c=Counter()
            for r in cases:
                used=r["selected"] if key=="selected" else key
                v=r[used]
                c.update(switches=used=="switched",regains=v["regain"] is not None,
                         conceded=v["conceded"],scored=v["scored"])
            arms[key]=c
        totals[name]=dict(cases=len(cases),matches=len({r["seed"] for r in cases}),arms=arms,
                          label_disagreements=sum(len(set(r["votes"]))>1 for r in cases))
    a,b=(totals["live"]["arms"][k] for k in ("usual","selected"))
    c,d=(totals["recorded follow-up"]["arms"][k] for k in ("usual","selected"))
    passed=(b["switches"]>=3 and b["regains"]>=a["regains"] and b["conceded"]<=a["conceded"]
            and b["scored"]>=a["scored"] and (b["regains"]>a["regains"] or b["conceded"]<a["conceded"])
            and d["conceded"]<=c["conceded"] and d["regains"]>=c["regains"])
    save(OUT/(group+"-result.json"),dict(source=signature(source),totals=totals,passed=passed,choices=decisions))
    print(group,totals,passed,flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),coach=signature(Path(choose_switch.__code__.co_filename)),
        instruction=SYSTEM,timing=signature(TIMING/"design.json"),
        method="Use the same fourth-observation switch opportunity. Show both teams' projected approaches to "
        "the moving ball over 0.8 seconds, based only on the current state. An agreed switch under opposite "
        "one-token label assignments uses the verified switch trajectory. Otherwise use the usual control. "
        "Score the first actually changed switch per live fixture and separately all comparable fourth-tick "
        "switches in the native timing drill. Some situations occur in both datasets. Count each dataset "
        "separately. Allow a full-game trial only if live regains or concessions improve, neither deteriorates, "
        "live goals for hold and the fixed-follow-up regains and concessions also hold on both fixture sets."))
    paths=fixtures()
    for group in ("public","archived"):
        grade(group,paths[group])


if __name__=="__main__":
    main()
