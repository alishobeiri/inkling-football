"""Trace the open-play pass attempts directly preceding each goal conceded in a fresh medium block."""
import json
from pathlib import Path
import sys

from audit_attack_origins import origins
from fit_pass_counter_risk import OUT,consequence
from match_store import load_match,save
from opponent_receiver import weights
from pass_counter_risk import POWER,briefing,pass_facts,predictions,ready


def review(folder):
    cfg=json.loads((OUT/"calibration.json").read_text())["config"]
    model=weights(cfg["path"],cfg["sha256"])
    report=[]
    for p in sorted(folder.glob("match-*.json")):
        game=load_match(p)
        if not game["score"][1]:
            continue
        rows=game["decisions"]+[dict(state=game["final_state"])]
        source={v["goal_tick"]:v for v in origins(game)[0] if v["goals"]}
        goals=[t for t in range(1,len(rows)) if rows[t]["state"]["score"][1]>rows[t-1]["state"]["score"][1]]
        assert len(goals)==game["score"][1]
        for t in goals:
            samples=[]
            for i in range(max(0,t-140),t):
                r=rows[i]
                if r["reply"] not in POWER or not ready(rows,i) or not consequence(rows[:t+1],i)[3]:
                    continue
                if r["state"]["score"]!=rows[t-1]["state"]["score"]:
                    continue
                x,f=pass_facts(rows,i,r["reply"])
                loss,danger,attack=map(float,predictions(x,model))
                cue=briefing(game,i) if "pass_counter_risk" in game["features"] else None
                samples.append(dict(tick=i,action=r["action"],passer=r["state"]["active"],likely_receiver=f["receiver"],
                                    counter=danger,flagged=danger>=cfg["threshold"],attack=attack,
                                    pressure=f["pressure"],lane=f["lane"],offered=cue[0] if cue else None))
            report.append(dict(seed=game["seed"],goal_tick=t,score=rows[t]["state"]["score"],
                               possession_origin=source.get(t,{}).get("origin"),passes=samples))
    save(folder/"pass-review.json",dict(goals=len(report),pass_linked=sum(bool(r["passes"]) for r in report),events=report))
    for r in report:
        print(r["seed"],r["goal_tick"],r["possession_origin"],[(x["action"],round(x["counter"],2),bool(x["offered"])) for x in r["passes"]])


if __name__=="__main__":
    review(Path(sys.argv[1]))
