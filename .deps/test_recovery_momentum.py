"""Calibrate a live forecast of retreat, then compare targeted first-button prompts in full medium games."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from audit_turnover_steps import OUT, events, totals
from branch_fable_turnovers import SOURCE as FABLE
from match_analysis import score_totals
from match_store import load_match, save
from player_context import system_prompt
from recovery_momentum import GUIDE, briefing, facts, onset
from sampling_protocol import MENU_SUFFIX
from test_carry_pressure import improved
from test_central_break import OUT as CENTRAL
from test_restart_flight import SCENARIO, fixtures, qualification, twenty_clean_wins
from test_turnover_duels import DEST as DUELS

OUT = OUT / "predicted-first-step"
SYSTEM = system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX


def examples(path):
    g = load_match(path)
    rows = g["decisions"]
    return [(facts(rows,c["tick"])[0],int(c["away"] and c["stable"]))
            for c in events(g) if c["gap"]>=1 and onset(rows,c["tick"])]


def describe(linear,y,t):
    predicted = linear>=t
    right = int(y[predicted].sum())
    count = int(predicted.sum())
    return dict(positions=len(y),actual=int(y.sum()),predicted=count,correct=right,
                precision=right/max(1,count),recall=right/max(1,int(y.sum())))


def calibrate():
    groups = {"fit":[*(CENTRAL/"development/usual").glob("match-*.json"),*(CENTRAL/"confirmation/usual").glob("match-*.json")],
              "threshold":list((DUELS/"development/usual").glob("match-*.json")),
              "check":list((DUELS/"confirmation/usual").glob("match-*.json"))}
    assert len(set(p.name for paths in groups.values() for p in paths))==sum(map(len,groups.values()))==120
    data = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name,paths in groups.items():
            xs,ys=zip(*(a for batch in pool.map(examples,sorted(paths)) for a in batch))
            data[name] = np.asarray(xs),np.asarray(ys)
    x,y=data["fit"]
    avg,scale=x.mean(0),np.maximum(.01,x.std(0))
    design=np.column_stack((np.ones(len(x)),(x-avg)/scale))
    w=np.zeros(design.shape[1])
    ridge=np.diag([.001]+[2.]*(len(w)-1))
    for _ in range(20):
        prob=1/(1+np.exp(-np.clip(design@w,-35,35)))
        curvature=prob*(1-prob)
        delta=np.linalg.solve(design.T@(design*curvature[:,None])+ridge,design.T@(prob-y)+ridge@w)
        w-=delta
        if np.max(abs(delta))<1.e-6:
            break
    weights=w[1:]/scale
    bias=w[0]-avg@weights
    cx,cy=data["threshold"]
    val=cx@weights+bias
    choices=[(cut,describe(val,cy,cut)) for cut in np.linspace(-3.5,3.5,71)]
    candidates=[(cut,r) for cut,r in choices if r["precision"]>=.65 and r["correct"]>=8]
    if not candidates:
        save(OUT/"calibration.json",dict(stopped="low precision on calibration",positions=len(cy)))
        return None
    threshold,_=max(candidates,key=lambda pair:(pair[1]["recall"],pair[1]["precision"]))
    rows={name:describe(x@weights+bias,y,threshold) for name,(x,y) in data.items()}
    model=dict(weights=weights.tolist(),bias=float(bias),threshold=float(threshold))
    save(OUT/"calibration.json",dict(source="Only visible position, velocity, held direction and nearby defenders are "
         "used at decision time. The training label is sustained movement away by the same controlled shirt over three ticks.",
         measurements=rows,model=model))
    print("movement forecast",rows,flush=True)
    return model if rows["check"]["precision"]>=.60 and rows["check"]["correct"]>=10 else None


def measure(stage,mode,seeds,model):
    cfg=json.loads((FABLE/"features.json").read_text())
    if mode!="original":
        cfg["recovery_momentum"]=dict(**model,system=SYSTEM,strategy=mode)
    cases=[]
    scores=[]
    choices=0
    for g in fixtures(OUT/stage/mode,cfg,seeds):
        cases.extend(events(g))
        scores.append(g["score"])
        if mode!="original":
            for i,row in enumerate(g["decisions"]):
                if cue:=briefing(g,i):
                    assert row["reply"] in cue[1]
                    choices+=1
    return dict(**score_totals(scores),scores=scores,steps=totals(cases),choices=choices)


def main():
    OUT.mkdir(exist_ok=True)
    stages={"development":list(range(10713,10733)),"confirmation":list(range(10733,10773))}
    save(OUT/"design.json",dict(parent=str(FABLE),stages=stages,
         method="At the first observed opponent touch after our possession, predict sustained movement away from the "
         "initial ball position. Include turnover opportunities where a change of controlled shirt would disrupt a "
         "three-tick observation as negatives. Fit on 60 games, select the highest recall with at least 65% precision "
         "on 20 games, and require at least 60% precision on a further 40. Compare turning to the ball or covering "
         "the goal-side passing lane if a teammate is closer, against the exact Fable parent.",
         gate="Require fewer retreats per measurable turnover, equal or improved goals conceded and clean wins with "
         "strict improvement in at least one, at least 85% of goals scored, and within one win. Repeat on 40 new games."))
    model=calibrate()
    if model is None:
        save(OUT/"decision.json",dict(stopped="calibration"))
        return
    modes=("original","turn","cover")
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={k:pool.submit(measure,stage,k,seeds,model) for k in modes}
            results={k:j.result() for k,j in jobs.items()}
        save(OUT/f"{stage}.json",results)
        print(stage,{m:[r[x] for x in ("wins","clean_wins","goals_for","goals_against","choices")] for m,r in results.items()},flush=True)
        b=results["original"]
        eligible=[k for k in modes[1:] if improved(results[k],b) and results[k]["choices"] and
                  results[k]["steps"]["away"]*b["steps"]["eligible"]<b["steps"]["away"]*results[k]["steps"]["eligible"]]
        if not eligible:
            save(OUT/"decision.json",dict(stopped=stage))
            return
        selected=max(eligible,key=lambda k:(results[k]["clean_wins"],-results[k]["goals_against"],results[k]["goals_for"]))
        modes=("original",selected)
    p,r=qualification(OUT/"confirmation"/selected,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(p,"hard")


if __name__=="__main__":
    main()
