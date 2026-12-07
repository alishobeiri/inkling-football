"""Separate the effects of updated aim and updated player positions on a pending receiver forecast."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep

from check_receiver_forecasts_during_the_kick import OUT as FORECASTS
from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature, verified_game
from match_store import save
from pass_release_direction import near_passer
from pass_release_routes import route
from replay_box_entry_choices import fixtures


OUT = FORECASTS/"heading-or-movement"


def classify(path_events):
    path,events = path_events
    rows = verified_game(path.parent,int(path.stem[6:]))["decisions"]
    observations = []
    for event in events:
        old,new = (event["guesses"].get(t,{}) for t in ("0","2"))
        if not old.get("geometry") or not new.get("geometry"):
            continue
        t=event["tick"]
        before,after=(rows[i]["state"] for i in (t,t+2))
        forecast={}
        for name,pitch,heading in (("request",before,old["held"]),("new_heading",before,new["held"]),
                                   ("new_positions",after,old["held"]),("both",after,new["held"])):
            target=route(pitch,heading,"p")
            forecast[name]=target["shirt"] if target else None
        check(forecast["request"]==old["geometry"][0] and forecast["both"]==new["geometry"][0],
              "Receiver forecasts disagree at recorded stages")
        observations.append(dict(seed=event["seed"],tick=t,truth=event["label"],forecast=forecast,
            changed_heading=old["held"]!=new["held"],near_at_update=near_passer(after,before["active"]),
            remaining_ticks=event["contact"]-(t+2)))
    return observations


def counts(events):
    groups={}
    for e in events:
        labels=["all", "changed_heading" if e["changed_heading"] else "same_heading"]
        if e["remaining_ticks"]>0 and e["near_at_update"]:
            labels.append("near_before_contact")
        for label in labels:
            c=groups.setdefault(label,Counter())
            c["kicks"]+=1
            for name,shirt in e["forecast"].items():
                c[name+"_correct"]+=int(shirt==e["truth"])
                c[name+"_abstained"]+=int(shirt is None)
                c[name+"_false_keeper"]+=int(shirt==0 and e["truth"]!=0)
    return groups


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(FORECASTS/"design.json"),
        method="Use the same executed kicks with available forecasts at the request and two ticks later. "
               "Recompute the second forecast holding either the pitch or the direction fixed. Count a missing "
               "hybrid forecast as a miss. A separate group requires at least one further tick until contact "
               "and the ball still within reach. Only the forecast inputs are varied; the actual kick is fixed."))
    result={}
    paths_by_group=fixtures()
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            paths=paths_by_group[group]
            source=FORECASTS/(group+"-forecasts.json")
            while not source.exists():
                sleep(15)
            data=read(source)
            jobs=[(p,[e for e in data if e["seed"]==int(p.stem[6:])]) for p in paths]
            cases=[e for batch in pool.map(classify,[j for j in jobs if j[1]]) for e in batch]
            result[group]=dict(matches=len(paths),source=signature(source),groups=counts(cases))
            save(OUT/(group+"-cases.json"),cases)
            save(OUT/"results.json",result)
            print(group,result[group]["groups"],flush=True)


if __name__=="__main__":
    main()
