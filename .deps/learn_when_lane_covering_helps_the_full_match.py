"""Learn from whole-match returns whether to adopt the covering tactic at its first changed input."""
from pathlib import Path
import sys
from time import sleep

import numpy as np

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import check,identity,read,signature,verified_game
from mark_the_pass_while_a_teammate_closes import NAME
from match_store import save
from play_defensive_context_through_full_time import PARENT,engine,settings,study
from replay_box_entry_choices import fixtures
from test_counterattack_outlet_context import cached_player


OUT=study(NAME)/"full-time-returns-on-other-seeds"


def features(rows,t,cue):
    s=rows[t]["state"]
    history=rows[max(0,t-100):t]
    occupied=sum(r["state"]["possession"][0]==1 and r["state"]["ball"][0]<-.5 for r in history)
    return [s["steps_left"]/3000,min(3,s["score"][0]),occupied/max(1,len(history)),
            cue["helper_gap"],cue["helper_gap"]-cue["helper_future"],cue["gap"],cue["reach"],
            cue["clear"],cue["carrier_goal"],cue["carrier_goal"]-cue["receiver_goal"],cue["goal_line_gap"]]


def team_score(score):
    gf,ga=score
    return gf-1.5*ga+int(gf>ga)+int(gf>ga==0)


def samples(group,paths):
    trial=NAME+"-archive" if group=="archived" else NAME
    source=OUT if group in ("train","tune") else study(trial)
    data=[]
    for path in paths:
        r,=read(source/trial/path.name.replace("match-","seed-"))["records"]
        check(signature(path)==r["source_sha256"] and r["decisions"]==3001,"Wrong full-match pair")
        t=r["first_changed_frame"]
        x=None
        if t is not None:
            e=next(v for v in r["lane_cover_choices"] if v["tick"]==t)
            game=verified_game(path.parent,r["seed"])
            check(game["decisions"][t]["reply"]==e["original"]!=e["key"],"The first cover choice did not diverge")
            x=features(game["decisions"],t,e)
        else:
            check(r["current"]==r["challenger"],"Equal inputs produced different scores")
        data.append(dict(seed=r["seed"],current=r["current"],challenger=r["challenger"],first_changed_frame=t,x=x))
    return data


def fit(rows):
    rows=[r for r in rows if r["x"] is not None]
    values=np.array([r["x"] for r in rows])
    mean=values.mean(axis=0)
    scale=values.std(axis=0).clip(.05)
    z=np.column_stack((np.ones(len(rows)),((values-mean)/scale).clip(-3,3)))
    delta=np.array([team_score(r["challenger"])-team_score(r["current"]) for r in rows])
    penalty=np.eye(z.shape[1])*len(rows)
    penalty[0,0]=0
    beta=np.linalg.solve(z.T@z+penalty,z.T@delta)
    return dict(mean=mean.tolist(),scale=scale.tolist(),beta=beta.tolist(),informative_matches=len(rows))


def select(x,model,margin):
    if x is None:
        return False
    z=((np.asarray(x)-model["mean"])/model["scale"]).clip(-3,3)
    return np.r_[1.,z]@model["beta"]>margin


def evaluate(rows,model,margin):
    chosen=[bool(select(r["x"],model,margin)) for r in rows]
    reports={}
    for reference in ("current","challenger"):
        pairs=[]
        for r,use in zip(rows,chosen,strict=True):
            differs=use if reference=="current" else not use
            pairs.append(dict(seed=r["seed"],current=r[reference],challenger=r["challenger" if use else "current"],
                              first_changed_frame=r["first_changed_frame"] if differs else None))
        reports[reference]=comparison(pairs)
    return dict(enabled=sum(chosen),eligible=sum(r["x"] is not None for r in rows),comparisons=reports)


def main():
    groups=fixtures()
    current=PARENT/"players/current"
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(coaching=settings(NAME),frozen_player=identity(current),
        code=signature(Path(__file__)),runner=signature(Path(engine.__code__.co_filename)),
        fixtures={k:[str(p) for p in ps] for k,ps in groups.items()},
        method="On 80 training and 20 tuning fixtures play two full matches from the same kickoff. At the first "
        "input where the covering tactic differs, either adopt it for the remainder of the match or retain the "
        "incumbent throughout. Both continue making their own hosted decisions. Fit a ridge prediction of the "
        "paired full-time difference in goals for minus 1.5 times goals against plus win and clean-win bonuses. "
        "Use only field measurements and observed history at the first choice. Select a margin on 20 tuning "
        "seeds and grade once on 40 public and 60 separate fixtures against both constant policies. This tests "
        "a decision about the rest of the match; it does not attribute the entire final score to one movement."))
    for group in ("train","tune"):
        paths=groups[group]
        check(all(identity(folder)==identity(current) for folder in {p.parent for p in paths}),"Different training player")
        cache=cached_player(paths[0].parent)
        try:
            records=collect(paths,NAME,cache,OUT,__file__)
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        check(len(records)==len(paths) and all(r["decisions"]==3001 for r in records),"Incomplete full-match returns")
        save(OUT/(group+"-scorecard.json"),comparison(records))
        print(group,len(records),"full-time training pairs",flush=True)
    model=fit(samples("train",groups["train"]))
    tune=samples("tune",groups["tune"])
    def rank(v):
        margin,r=v
        stats=r["comparisons"]["current"]["totals"]["challenger"]
        return (all(a["passed"] for a in r["comparisons"].values()),stats["clean_wins"],-stats["goals_against"],
                stats["wins"],stats["goals_for"],margin)
    trials=[(m,evaluate(tune,model,m)) for m in (-.5,-.25,0,.25,.5)]
    # A gate that never exercises both choices adds nothing to the two constant players.
    mixed=[v for v in trials if 0<v[1]["enabled"]<v[1]["eligible"]]
    if not mixed:
        save(OUT/"decision.json",dict(advance=False,reason="No mixed strategy on tuning fixtures"))
        return
    margin,tuning=max(mixed,key=rank)
    frozen_json(OUT/"model.json",dict(model=model,margin=margin,tuning=tuning))
    passed=True
    for group in ("public","archived"):
        directory=study(NAME+("-archive" if group=="archived" else ""))
        while not (directory/"scorecard.json").is_file():
            sleep(5)
        result=evaluate(samples(group,groups[group]),model,margin)
        save(OUT/(group+"-result.json"),result)
        passed &= all(v["passed"] for v in result["comparisons"].values())
        print(group,result["enabled"],result["comparisons"]["current"]["totals"],flush=True)
    save(OUT/"decision.json",dict(advance=passed))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        check(sys.argv[3]==NAME,"Unexpected pass-lane policy")
        engine(Path(sys.argv[2]),NAME,output=OUT)
    else:
        main()
