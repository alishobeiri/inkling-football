"""Reassess a defensive movement from each changed observation for up to a second."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import sleep

from check_reference_footwork_in_our_box import OUT as REFERENCE
from collect_hard_context_examples import OUT as PRIOR
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import WINDOW
from hard_demonstration_read import logits
from hard_evals import check,read,signature,verified_game
from match_store import save
from player_context import ACTION_KEYS
from replay_box_entry_choices import fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE, buttons, outcome


OUT=NATIVE/"responsive-footwork"
STEPS=10


@lru_cache(maxsize=1)
def prior():
    return read(PRIOR/"model.json")


def runner_may_continue(s,initial):
    return (s["score"]==initial["score"] and s["mode"]=="normal" and s["active"]==initial["active"]
            and s["possession"]==initial["possession"])


def pick(history,scout,usual):
    i=len(history)-1
    model=prior()
    scores=logits(history,i,scout,model["spatial"],model)
    legal=set(buttons(history[i]["state"],usual))&set(ACTION_KEYS)
    return max((k for k in ACTION_KEYS if k in legal),key=lambda k:scores[ACTION_KEYS.index(k)])


def fixture(job):
    from football_loop import state
    group,path=job
    dest=OUT/group/path.name
    stamps=[signature(path),signature(NATIVE/group/path.name),signature(REFERENCE/group/path.name)]
    if dest.is_file():
        report=read(dest)
        check(report["sources"]==stamps,"Changed responsive-footwork replay inputs")
        return report
    game=verified_game(path.parent,int(path.stem[6:]))
    rows=game["decisions"]
    reference=read(REFERENCE/group/path.name)
    pack=read(NATIVE/group/path.name)
    check(reference["source"]==pack["source"]==stamps[0],"Mismatched frozen footwork source")
    cases={}
    for e,p in zip(pack["events"],reference["events"],strict=True):
        check(e["tick"]==p["tick"] and e["usual"]==p["usual"],"Mismatched measured input")
        cases[e["tick"]]=(e,p)
    results=[]
    if cases:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0]
                for t in range(max(cases)+1):
                    if t in cases:
                        e,p=cases[t]
                        initial=rows[t]["state"]
                        snap=env.get_state()
                        check(state(raw,game["view"],game["features"])==initial,"Different full-match opening")
                        # Four observed decisions suffice for this historical imitation's feature encoder.
                        history=list(rows[max(0,t-4):t])
                        inputs,future=[],[]
                        s=initial
                        active=True
                        reactive=0
                        for j,r in enumerate(rows[t:t+WINDOW]):
                            key=r["reply"]
                            active=active and j<STEPS and runner_may_continue(s,initial)
                            if active:
                                history.append(dict(state=s))
                                key=pick(history,game["features"]["demonstration_scout"],None if j else key)
                                history[-1]["reply"]=key
                                reactive+=1
                            inputs.append(key)
                            s=state(env.step(ids[keys[key]])[0][0],game["view"],game["features"])
                            future.append(s)
                        check(inputs[0]==p["imitation"],"Different first predicted button")
                        env.set_state(snap)
                        check(future==[state(env.step(ids[keys[k]])[0][0],game["view"],game["features"]) for k in inputs],
                              "Responsive movement failed deterministic GRF replay")
                        results.append(dict(tick=t,usual=e["arms"][e["usual"]],single=e["arms"][p["imitation"]],
                                            responsive=outcome(initial,future),reactive_ticks=reactive,
                                            additional_changes=sum(a!=b["reply"] for a,b in zip(inputs[1:],rows[t+1:t+WINDOW],strict=True))))
                        env.set_state(snap)
                    raw=env.step(ids[rows[t]["action"]])[0][0]
            finally:
                env.close()
    report=dict(sources=stamps,seed=game["seed"],events=results)
    save(dest,report)
    return report


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(REFERENCE/"design.json"),
        method="At every box-entry cue replay the frozen public-state imitation from its actual observed state "
        "for up to one second. Recompute on every tick. Stop on a change of defender, carrier, score or game mode. "
        "Compare five-second outcomes with the incumbent and changing only the first button. Verify the first "
        "button against the separately generated reference table and replay every observed state twice. "
        "These are offline coaching trials. To offer repeated reviews to Inkling, require fewer concessions, "
        "preserved goals scored and regains and no additional penalties versus both alternatives on each held group."))
    passed=True
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            (OUT/group).mkdir(exist_ok=True)
            pending=list(fixtures()[group])
            games=[]
            while pending:
                ready=[p for p in pending if (NATIVE/group/p.name).exists() and (REFERENCE/group/p.name).exists()]
                if not ready:
                    sleep(4)
                    continue
                games.extend(pool.map(fixture,[(group,p) for p in ready]))
                pending=[p for p in pending if p not in ready]
            events=[e for g in games for e in g["events"]]
            counts={}
            for arm in ("usual","single","responsive"):
                c=Counter()
                for e in events:
                    a=e[arm]
                    c.update(ga=int(a["conceded"]),gf=int(a["scored"]),regains=int(a["regain"] is not None),
                             penalties=int(a["penalty"]))
                counts[arm]=dict(c)
            r=counts["responsive"]
            passed_group=all(r["ga"]<counts[k]["ga"] and r["gf"]>=counts[k]["gf"] and
                             r["regains"]>=counts[k]["regains"] and r["penalties"]<=counts[k]["penalties"]
                             for k in ("usual","single"))
            passed &= passed_group
            summary=dict(cases=len(events),changed_followup=sum(e["additional_changes"]>0 for e in events),
                         totals=counts,passed=passed_group)
            save(OUT/(group+"-result.json"),summary)
            print(group,summary,flush=True)
    save(OUT/"decision.json",dict(advance=passed))


if __name__=="__main__":
    main()
