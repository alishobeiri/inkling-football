"""Estimate what short-range attacking and defensive chances add to eventual clean-win probability."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json

import numpy as np

from compare_clean_defenses import frozen_json
from fit_clean_win_value import OUT as CLOCK, clock_features, fixture_groups, paired, probability
from match_store import load_match,save
from receipt_field_value import features, scores
from test_receipt_outlet_matches import STUDY

OUT=CLOCK/"next-goal-adjustment"


@lru_cache(maxsize=60000)
def board_value(gf,steps):
    if steps<=0:return float(gf>0)
    return float(probability(clock_features(gf,steps),heads()[0]))


@lru_cache(maxsize=1)
def heads():
    clock=json.loads((CLOCK/"model.json").read_text());assert clock["dimension"]==8
    near=json.loads((STUDY/"field-value.json").read_text());assert near["report"]["usable"]
    return clock,near


def components(state):
    gf,ga=state["score"];left=state["steps_left"]
    if ga:return 0.,0.
    prior=board_value(gf,left)
    if left<=0:return prior,0.
    near=heads()[1]
    p_for,p_against=scores(features(state),near);avg_for,avg_against=near["rates"]
    # How much more likely is a goal here than during the average fifteen-second passage?
    # Conceding sends clean-win probability to zero, whatever the lead.
    same=board_value(gf,max(0,left-150));ahead=board_value(gf+1,max(0,left-150))
    residual=((p_for-avg_for)*(ahead-same)-(p_against-avg_against)*same)*min(left/150,1.)
    return prior,residual


def adjusted(state,strength):
    p,d=components(state)
    return max(0.,min(1.,p+strength*d))


def samples(path):
    g=load_match(path);rows=g["decisions"];target=int(g["score"][0]>0 and not g["score"][1])
    data=[]
    for i in range(g["seed"]%20,len(rows),20):
        s=rows[i]["state"]
        if s["score"][1]:break
        data.append((*components(s),target))
    return data


def performance(data,strength):
    pred=np.clip(data[:,0]+strength*data[:,1],0,1)
    return dict(states=len(data),brier=float(((pred-data[:,2])**2).mean()),
                forecast=float(pred.mean()),observed=float(data[:,2].mean()))


def main():
    OUT.mkdir(exist_ok=True);groups=fixture_groups()
    strengths=(0.,.5,1.,2.)
    frozen_json(OUT/"design.json",dict(method="Start with score and clock. Independently estimated near-term goal probabilities use older hard games, ending before these matches. Add the estimated excess value of a goal for or against within fifteen seconds versus the average position. Select the strength on the forty calibration games by lowest Brier error, then compare to the clock on the 160 held games. Check paired match directions separately where the two branches still have the same score after thirty seconds. Require improved Brier and at least ten such resolved comparisons with above 60% accuracy before using it as a movement reward.",strengths=list(strengths)))
    with ProcessPoolExecutor(3) as pool:
        arrays={name:np.array([r for group in pool.map(samples,groups[name]) for r in group]) for name in ("select","held")}
    tuning=[performance(arrays["select"],s) for s in strengths]
    strength=min(zip(strengths,tuning),key=lambda x:x[1]["brier"])[0]
    base,model=[performance(arrays["held"],s) for s in (0.,strength)]
    pairs=paired(strength,adjusted);dec=pairs["decisive"]
    qualified=bool(model["brier"]<base["brier"] and dec["same_score_ranked"]>=10 and
                   dec["same_score_correct"]>.6*dec["same_score_ranked"])
    result=dict(strength=strength,tuning=tuning,held=dict(clock=base,pitch=model),pair_counts=dec,qualified=qualified)
    save(OUT/"paired.json",pairs["all"]);save(OUT/"report.json",result);print(result,flush=True)


if __name__=="__main__":main()
