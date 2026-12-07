"""Compare count and defensive cost of pitch-wide non-shot turnovers on new matched fixtures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from audit_turnover_penalty import PROJECT
from match_analysis import score_totals
from match_store import load_match,save
from possession_endings import endings,expected_turnover_cost,rates
from test_outlet_windup import OUT as WIND
from test_retention_carries import OUT as CARRY
from test_whole_pitch_retention import OUT as PITCH


def one(path):
    g=load_match(path)
    return dict(seed=g["seed"],score=g["score"],counts=endings(g))


if __name__=="__main__":
    risk=json.loads((PROJECT/"turnover-cost-validation.json").read_text())
    calibrated={r["seed"] for r in risk["predictions"]}
    assert risk["passed"]
    wind=WIND/"direction-decisions"
    fresh=Path(json.loads((wind/"decision.json").read_text())["qualification"])
    groups={"direction cue, 80 fixtures":{
                "regular":[wind/"development/regular",wind/"confirmation/regular",fresh/"paired-offside-player"],
                "hold":[wind/"development/hold",wind/"confirmation/hold",fresh]},
            "pass duration, both halves":{m:[PITCH/"development"/m] for m in ("regular","retain")},
            "carrying under pressure":{m:[CARRY/"development"/m] for m in ("regular","brake","control")}}
    result={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for label,dirs in groups.items():
            result[label]={}
            expected=None
            for m,group in dirs.items():
                files=[p for d in group for p in sorted(d.glob("match-*.json"))]
                seeds={int(p.stem.split("-")[-1]) for p in files}
                assert seeds.isdisjoint(calibrated) and len(seeds)==len(files)==(80 if len(group)==3 else 20)
                assert expected is None or expected==seeds
                expected=seeds
                c=Counter()
                scores=[]
                for g in pool.map(one,files):
                    c.update(g["counts"])
                    scores.append(g["score"])
                result[label][m]=dict(matches=len(files),counts=c,per_100=rates(c),score=score_totals(scores),
                    expected_goal_cost_per_game=expected_turnover_cost(c,risk["estimated_risk"])/len(files))
    save(PROJECT/"retention-trials-scorecard.json",dict(trials=result,method="Freeze three turnover cost "
         "estimates calibrated on 204 separate fixtures. Apply them to observed non-shot giveaways. "
         "The cost covers the first surviving opposing possession, not goals from restarts or every "
         "subsequent attack. Report the actual score and the estimated cost side by side."))
    for group,arms in result.items():
        print(group,{m:(v["per_100"]["giveaways"],round(v["expected_goal_cost_per_game"],3)) for m,v in arms.items()})
