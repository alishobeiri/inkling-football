"""Test a held-out opponent forecast against the same offside-line menu without probabilities."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from time import sleep

import numpy as np

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature,verified_game
from let_inkling_set_the_defensive_line import OUT as GEOMETRY,SYSTEM,cases,outcomes
from match_store import save
from predict_the_pass_or_dribble_at_our_line import OUT as FORECAST,features,probs
from read_our_defensive_offside_line import read_line
from replay_box_entry_choices import fixtures
from replay_outlet_options_on_fresh_games import replay_menus
from test_counterattack_outlet_context import cached_player


OUT=FORECAST/"defender-choices"
REPLAYS=OUT/"new-actions"


def with_forecast(text,tag,s,heads):
    a=read_line(s)
    ps=100*probs(features(s,a),heads)
    rounded=np.floor(ps).astype(int)
    for j in np.argsort(rounded-ps)[:100-rounded.sum()]:
        rounded[j]+=1
    prefix,first,choices=text.partition(tag["options"][0]+"=")
    check(bool(first),"Missing first option in the defensive line menu")
    view=(f"In the next 4 s of comparable Hard play, #{a['runner']} gets the ball first {rounded[0]}%, "
          f"#{a['carrier']} dribbles through the current line first {rounded[1]}%, other outcome {rounded[2]}%. ")
    return prefix+view+first+choices


def choose_file(path,group,cache,heads):
    dest=OUT/"choices"/group/path.name
    stamp=signature(path)
    if dest.exists():
        check(read(dest)["source"]==stamp,"Different source for line forecasts")
        return
    g=verified_game(path.parent,int(path.stem[6:]))
    picks={}
    for t,_,__,geo,tag in cases(g):
        s=g["decisions"][t]["state"]
        text=with_forecast(geo,tag,s,heads)
        key=cache.choose(text,SYSTEM)
        check(key in tag["options"],"Unlisted response to the forecast")
        picks[str(t)] = dict(button=key,text=text)
    save(dest,dict(seed=g["seed"],source=stamp,picks=picks))


def old_record(path,group):
    packet=GEOMETRY/group/path.name.replace("match-","seed-")
    return {e["tick"]:e for e in read(packet)["records"]}


def engine(path,group):
    original=old_record(path,group)
    picks=read(OUT/"choices"/group/path.name)["picks"]
    def missing(game):
        for t,kind,plain,geo,tag in cases(game):
            k=picks[str(t)]["button"]
            if k not in original[t]["arms"]:
                yield (t,kind,plain,geo,dict(tag,forecast=k))
    replay_menus(path,group,REPLAYS,missing,(SYSTEM,SYSTEM),outcomes,
                 diagnostic_buttons=lambda tag:dict(forecast=tag["forecast"]))


def main():
    check(read(FORECAST/"decision.json")["test_on_buttons"],"Line forecast failed held-out tests")
    OUT.mkdir(exist_ok=True)
    REPLAYS.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),model=signature(FORECAST/"estimates.json"),
        geometry=signature(GEOMETRY/"design.json"),method="At all eligible defensive-line openings, ask the same "
        "hosted player to choose from the identical options with a frozen four-second forecast added. Reuse "
        "identical complete native branches when available, and natively replay every new choice. Compare to "
        "both ordinary play and the unscored line menu on both development cohorts. Require no extra goals "
        "against or lower goal difference pooled or within either cohort, no lower pooled secure regains, and "
        "fewer pooled goals against or fewer breakthroughs on each cohort against each comparator."))
    groups=fixtures()
    heads=read(FORECAST/"estimates.json")["models"]["movement"]
    # Issue every forecast prompt before reading any unscored action results.
    for group in ("public","archived"):
        paths=groups[group]
        (OUT/"choices"/group).mkdir(exist_ok=True,parents=True)
        cache=cached_player(paths[0].parent)
        try:
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(lambda p:choose_file(p,group,cache,heads),paths))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
    reports={}
    for group in ("public","archived"):
        while not (GEOMETRY/(group+"-scorecard.json")).is_file():
            sleep(5)
        paths=groups[group]
        cache=cached_player(paths[0].parent)
        try:
            additional=collect(paths,group,cache,REPLAYS,__file__)
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        extra={(e["seed"],e["tick"]):e for e in additional}
        totals={k:Counter() for k in ("usual","line","forecast")}
        changes=Counter()
        count=0
        for path in paths:
            g=read(OUT/"choices"/group/path.name)
            original=old_record(path,group)
            check(set(original)=={int(t) for t in g["picks"]},"Line and odds tested different states")
            for t,e in original.items():
                new=g["picks"][str(t)]["button"]
                usual=e["choices"]["usual"]
                line=e["choices"]["valued"]
                changes.update(over_usual=new!=usual,over_line=new!=line)
                if new in e["arms"]:
                    trial=e["arms"][new]
                else:
                    rerun=extra.pop((g["seed"],t))
                    check(rerun["arms"][usual]==e["arms"][usual],"Replayed ordinary trajectory differs")
                    trial=rerun["arms"][new]
                for key,arm in (("usual",e["arms"][usual]),("line",e["arms"][line]),("forecast",trial)):
                    totals[key].update(arm["outcomes"])
                count+=1
        check(not extra and count==read(GEOMETRY/(group+"-scorecard.json"))["openings"],"Unmatched branch")
        report=dict(cases=count,newly_replayed=len(additional),changes=changes,totals=totals)
        reports[group]=report
        save(OUT/(group+"-scorecard.json"),report)
        print(group,count,changes,{k:(v["live_goals_against"],v["opponent_through"],v["regain"]) for k,v in totals.items()},flush=True)
    def improves(key):
        deltas=[]
        for v in reports.values():
            a,b=v["totals"][key],v["totals"]["forecast"]
            deltas.append({m:b[m]-a[m] for m in ("live_goals_against","live_goals_for","opponent_through","regain")})
        return (all(d["live_goals_against"]<=0 and d["live_goals_for"]>=d["live_goals_against"] for d in deltas)
                and (sum(d["live_goals_against"] for d in deltas)<0 or all(d["opponent_through"]<0 for d in deltas))
                and sum(d["regain"] for d in deltas)>=0)
    save(OUT/"decision.json",dict(advance=improves("usual") and improves("line")))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
