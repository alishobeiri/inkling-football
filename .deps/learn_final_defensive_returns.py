"""Estimate a recovery move's advantage from paired final goal differences."""
import numpy as np

from audit_pre_receipt_motion import groups
from coach_defensive_examples import wait_for
from compare_clean_defenses import frozen_json
from finish_hard_recovery_returns import OUT as SOURCE
from match_analysis import score_totals
from match_store import load_match, save
from play_crowded_warning import read
from recovery_action_values import features

OUT=SOURCE/"action-ranking"


def dataset(stage):
    result=[]
    for path in groups()[stage]:
        cases=read(SOURCE/stage/path.name.replace("match-","seed-"))["records"]
        if not cases:
            continue
        r,=cases
        s=load_match(path)["decisions"][r["tick"]]["state"]
        x=features(s,r["tag"])
        result.append(dict(seed=r["seed"],x=[x[j] for j in (6,9,10,11)],
                           original=r["current"],alternative=r["alternative"],
                           chosen=r["factual"]==r["tag"]["alternative"]))
    return result


def fit(rows):
    x=np.array([r["x"] for r in rows])
    y=np.array([reward(r["alternative"])-reward(r["original"]) for r in rows])
    mu=x.mean(0)
    scale=np.maximum(.25,x.std(0))
    z=(x-mu)/scale
    w=np.linalg.solve(z.T@z+20*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return dict(mean=mu.tolist(),scale=scale.tolist(),w=w.tolist(),bias=float(y.mean()))


def reward(score):
    return score[0]-score[1]


def rank(rows,train,model=None):
    arms={k:[] for k in ("original","factual","value_filter","greedy_value")}
    picked=[]
    for r in rows:
        h=model if model is not None else fit([v for v in train if v["seed"]!=r["seed"]])
        value=h["bias"]+np.dot((np.array(r["x"])-h["mean"])/h["scale"],h["w"])
        actual=reward(r["alternative"])-reward(r["original"])
        chosen=r["chosen"] and value>0
        picked.append(dict(seed=r["seed"],predicted=float(value),observed=actual,
                           original_choice=r["chosen"],filtered_choice=bool(chosen)))
        for k,use in (("original",False),("factual",r["chosen"]),("value_filter",chosen),("greedy_value",value>0)):
            arms[k].append(r["alternative"] if use else r["original"])
    truthful=[v for v in picked if v["observed"]!=0]
    return dict(n=len(rows),totals={k:score_totals(v) for k,v in arms.items()},non_ties=len(truthful),
                direction_correct=sum(v["predicted"]*v["observed"]>0 for v in truthful),
                mean_squared_error=float(np.mean([(v["predicted"]-v["observed"])**2 for v in picked])),
                predict_no_change_error=float(np.mean([v["observed"]**2 for v in picked])),
                retained=sum(v["filtered_choice"] for v in picked),
                suppressed=sum(v["original_choice"] and not v["filtered_choice"] for v in picked))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(reward="Final goals scored minus final goals conceded.",
        method="One independently sampled opening per fixture, with both native outcomes verified to the final whistle. Regress the paired difference of final goal differences on goal depth, covering teammates, change in projected closing distance, and change in goal-side distance. Standardize using training examples only. Fixed ridge penalty 20. Compare leave-one-match-out training predictions and then a frozen model on untouched matches. Report a filter that can retain or suppress Inkling's original decision, and a diagnostic direct ranking, including squared error against always predicting no change. This is a retrospective diagnostic on isolated interventions."))
    wait_for(SOURCE/"screen.json")
    train=dataset("screen")
    model=fit(train)
    frozen_json(OUT/"model.json",model)
    training=rank(train,train)
    wait_for(SOURCE/"second.json")
    held=dataset("second")
    assert not {r["seed"] for r in held}.intersection(r["seed"] for r in train)
    report=dict(training=training,held=rank(held,train,model))
    save(OUT/"results.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
