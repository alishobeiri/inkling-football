"""Choose defensive responses to a carry using outcomes from paired replays of other Hard matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path

from compare_clean_defenses import frozen_json
from defend_the_ball_carrier_at_the_box import geometry
from defensive_switch import SWITCH_RULES
from hard_evals import check, read, signature, verified_game
from keeper_support import open_square_pass
from match_store import save
from phase_controls import keys_for
from pressure_controls import PRESSURE_RULES
from replay_box_entry_choices import OUT as NATIVE, fixtures
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from show_paired_outcomes_for_receivers import neighbors
from test_counterattack_outlet_context import cached_player


OUT=NATIVE/"match-evidence"
SYSTEM=("You defend the left goal with @. The opposing carrier is entering our penalty area. "
        "Compare the previous outcomes and current positions. Protect the shooting lane and check for a square pass. "
        "In the historical comparisons a press lasted 0.4 seconds. In live play you control its release. "
        + PRESSURE_RULES+" "+SWITCH_RULES+BALANCED_SUFFIX)


def inputs(s, key):
    return [*geometry(s,key),float(open_square_pass(s)),float("sprint" in s["sticky"])]


def recommendation(nearest, buttons, k, threshold):
    if len(nearest)<k:
        return
    candidates=[]
    for arm,button in buttons.items():
        if button==buttons["usual"]:
            continue
        v=Counter()
        for data in nearest[:k]:
            base,choice=data["usual"],data[arm]
            v.update(saved=int(base["conceded"] and not choice["conceded"]),
                     introduced=int(choice["conceded"] and not base["conceded"]),
                     extra_regains=int(base["regain"] is None and choice["regain"] is not None),
                     lost_regains=int(base["regain"] is not None and choice["regain"] is None),
                     box_ticks=base["box_ticks"]-choice["box_ticks"],goals=int(choice["scored"])-int(base["scored"]))
        net=v["saved"]-v["introduced"]
        regains=v["extra_regains"]-v["lost_regains"]
        if net>=threshold and regains>=0 and v["goals"]>=0:
            candidates.append((net,regains,v["box_ticks"],arm,v))
    if candidates:
        *_,arm,v=max(candidates,key=lambda z:z[:4])
        return arm,v


def wording(s, usual, arm, buttons, evidence, k):
    n=s["active"]
    who=s["possession"][1]
    gap=dist(metres(s["ours"][n]),metres(s["theirs"][who]))
    nearest,id_=min((dist(projected(s,"ours",i,5),projected(s,"theirs",who,5)),i)
                    for i,on in enumerate(s["ours_active"]) if on and i and i!=n)
    key=buttons[arm]
    controls=keys_for(True,True)
    name=controls[key].replace("_"," ")
    meaning={"cover":f"move {name} toward the shooting lane", "switch":"switch to the defender selected by the game",
             "controlled_press":"press the carrier with @", "teammate_press":"ask a teammate to press"}[arm]
    return (f'Their #{who} is carrying toward our box. @ #{n} is {gap:.1f} m from him. '
            f'Our #{id_} projects to be {nearest:.1f} m from him in 0.5 s. '
            f'{"An open" if open_square_pass(s) else "No clear"} square pass is visible. '
            f'Across {k} similar matches, changing the button prevented {evidence["saved"]} goals and '
            f'introduced {evidence["introduced"]} within five seconds. We gained {evidence["extra_regains"]} '
            f'additional recoveries and lost {evidence["lost_regains"]}. '
            f'{usual}=continue {controls[usual].replace("_"," ")} | {key}={meaning}')


def dataset(label,paths):
    rows=[]
    for p in paths:
        source=read(NATIVE/label/p.name)
        check(source["hashes"]["match"]==signature(p),"Different original game")
        if not source["events"]:
            continue
        g=verified_game(p.parent,source["seed"])
        for e in source["events"]:
            row=g["decisions"][e["tick"]]
            check(row["reply"]==e["buttons"]["usual"],"Different ordinary button")
            rows.append(dict(e,x=inputs(row["state"],row["reply"]),state=row["state"]))
    return rows


def report(rows, picks):
    count=Counter()
    for r,arm in zip(rows,picks,strict=True):
        a,b=r["arms"]["usual"],r["arms"][arm]
        count.update(cases=1,changed=int(arm!="usual"),before=int(a["conceded"]),after=int(b["conceded"]),
                     regains_before=int(a["regain"] is not None),regains_after=int(b["regain"] is not None),
                     saved=int(a["conceded"] and not b["conceded"]),introduced=int(b["conceded"] and not a["conceded"]),
                     gf_before=int(a["scored"]),gf_after=int(b["scored"]),box_ticks_before=a["box_ticks"],box_ticks_after=b["box_ticks"])
    return dict(count,passed=count["changed"]>=3 and count["before"]>count["after"] and
                count["gf_after"]>=count["gf_before"] and count["regains_after"]>=count["regains_before"])


def main():
    paths=fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(source=signature(NATIVE/"design.json"),evaluator=signature(Path(__file__)),
        method="Fit on eighty matches, one vote per match. Tune the number of matched positions and minimum net goals "
               "prevented on twenty other matches. Exclude recommendations that add concessions on balance, reduce "
               "attacking goals or lose secure regains on balance in the matched sample. Grade the frozen advice and "
               "the hosted choices separately on forty public and sixty archived fixtures. Require fewer goals against, "
               "as many goals for and secure regains, and at least three changes on each evaluation group."))
    bank=[dict(seed=e["seed"],x=e["x"],arms=e["arms"]) for e in dataset("train",paths["train"])]
    tune=dataset("tune",paths["tune"])
    near=[neighbors(e["x"],bank) for e in tune]
    trials=[]
    for k in (8,16,24):
        for threshold in (1,2):
            decisions=[recommendation(sample,e["buttons"],k,threshold) for sample,e in zip(near,tune,strict=True)]
            score=report(tune,[p[0] if p else "usual" for p in decisions])
            if score["changed"]>=3:
                trials.append((score["before"]-score["after"],score["regains_after"]-score["regains_before"],
                               score["box_ticks_before"]-score["box_ticks_after"],threshold,k))
    if not trials:
        save(OUT/"decision.json",dict(advance=False,reason="No setting offers three changes on tuning fixtures"))
        return
    *_,threshold,k=max(trials)
    frozen_json(OUT/"model.json",dict(k=k,threshold=threshold,bank=bank))
    results={}
    for label in ("public","archived"):
        rows=dataset(label,paths[label])
        cache=cached_player(paths[label][0].parent)
        def decide(e):
            suggestion=recommendation(neighbors(e["x"],bank),e["buttons"],k,threshold)
            if suggestion is None:
                return "usual","usual"
            arm,v=suggestion
            usual=e["buttons"]["usual"]
            picked=cache.choose(wording(e["state"],usual,arm,e["buttons"],v,k),SYSTEM)
            check(picked in (usual,e["buttons"][arm]),"Unexpected carry response")
            return arm, arm if picked!=usual else "usual"
        try:
            with ThreadPoolExecutor(3) as pool:
                choices=list(pool.map(decide,rows))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        results[label]={name:report(rows,[v[i] for v in choices]) for i,name in enumerate(("forecast","inkling"))}
        save(OUT/(label+"-choices.json"),[dict(seed=e["seed"],tick=e["tick"],forecast=v[0],choice=v[1])
                                         for e,v in zip(rows,choices,strict=True)])
        save(OUT/"results.json",results)
        print(label,results[label],flush=True)
    save(OUT/"decision.json",dict(advance=all(v["inkling"]["passed"] for v in results.values())))


if __name__=="__main__":
    main()
