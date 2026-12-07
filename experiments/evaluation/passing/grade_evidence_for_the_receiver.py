"""Grade a receiver's state-dependent choices on matched native branches, excluding its match from examples."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

from compare_box_cover_on_the_sprint_player import compare
from compare_clean_defenses import frozen_json
from compare_similar_receiving_choices import BASE,OUT,SYSTEM,evidence,features
from hard_decision_opportunities import assess
from hard_evals import check,read,signature
from match_store import save
from play_defensive_context_through_full_time import main as play,study
from test_counterattack_outlet_context import cached_player
from trace_the_sprint_players_matches import OUT as TRACES,load


def positions(group):
    while not (BASE/(group+"-result.json")).exists():
        sleep(5)
    events=[]
    paths=read(TRACES/"design.json")["fixtures"][group]
    for f in paths:
        p=Path(f)
        g=read(BASE/group/p.name)
        if g["events"]:
            source=TRACES/group/(p.stem+".json.gz")
            check(signature(source)==g["source"],"Receiving replay source changed")
            data=load(source)
            for e in g["events"]:
                s=data["states"][e["tick"]]
                check(e["usual"]==data["tape"][e["tick"]],"Different receiving input")
                events.append(dict(seed=g["seed"],info=features(e,s),**e))
    return events,Path(paths[0]).parent


def examples(events):
    return [dict(seed=e["seed"],tick=e["tick"],action=action,x=x,usual=e["arms"][e["usual"]],
                 alternative=e["arms"][k]) for e in events for k,(action,x) in e["info"].items()]


def grade(group,events,player,ref):
    original=read(BASE/(group+"-choices.json"))
    old={(r["seed"],r["tick"]):r["key"] for r in original}
    cache=cached_player(player)
    def pick(e):
        menu=evidence(e,e["info"],e["seed"],ref)
        key=cache.choose(menu,SYSTEM) if menu else e["usual"]
        check(key in e["buttons"],"Unlisted receiving button")
        return key
    try:
        with ThreadPoolExecutor(3) as pool:
            choices=list(pool.map(pick,events))
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    arms={k:Counter() for k in ("usual","geometry","paired_evidence")}
    changed=set()
    for e,key in zip(events,choices,strict=True):
        if key!=e["usual"]:
            changed.add(e["seed"])
        for name,k in (("usual",e["usual"]),("geometry",old.pop((e["seed"],e["tick"]))),("paired_evidence",key)):
            a=e["arms"][k]
            arms[name].update(a)
            o=assess(e["arms"],e["buttons"],e["usual"],k,"loss")
            arms[name].update(changed=int(k!=e["usual"]),sensitive=o["responsive"],good=o["picked_good"],
                              missed_no_goal_cost=o["missed_no_goal_cost"])
    check(not old,"Unmatched geometry-only choices")
    a,b=arms["usual"],arms["paired_evidence"]
    passed=(len(changed)>=3 and b["loss"]<min(a["loss"],arms["geometry"]["loss"]) and
            b["advance"]>=a["advance"] and b["goals_for"]>=a["goals_for"] and b["goals_against"]<=a["goals_against"])
    save(OUT/(group+"-choices.json"),[dict(seed=e["seed"],tick=e["tick"],key=k) for e,k in zip(events,choices,strict=True)])
    r=dict(positions=len(events),changed_matches=len(changed),arms=arms,passed=passed)
    save(OUT/(group+"-result.json"),r)
    print(group,r,flush=True)
    return passed


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),coach=signature(Path(features.__code__.co_filename)),
        parent=signature(BASE/"design.json"),method="Compare the same offered buttons and measured native branches "
        "with and without observed outcomes from similar encounters. Match on distance to goal, width, receiver "
        "movement, pressure relative to the run, and geometry of the actual alternative. Use the nearest ten "
        "distinct public match seeds per alternative, excluding the current match. Never use archived outcomes "
        "in examples. Grade against both the usual run and the existing geometry prompt. Require fewer losses, "
        "preserve progress and both goal counts on both cohorts, then check full games."))
    public,player=positions("public")
    ref=examples(public)
    frozen_json(OUT/"public-reference.json",ref)
    passed=grade("public",public,player,ref)
    archived,player=positions("archived")
    passed=grade("archived",archived,player,ref) and passed
    if passed:
        for group,suffix in (("public",""),("archived","-archive")):
            key="matched-receiving-outcomes"+suffix
            play(key)
            if not compare(group,"reassess-duel-speed"+suffix,key,"matched_receiving_choices") or not read(study(key)/"scorecard.json")["passed"]:
                break


if __name__=="__main__":
    main()
