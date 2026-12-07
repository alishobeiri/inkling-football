"""Distill reference movements on Inkling states and score their effect on held-out paired replays."""
from collections import Counter
import numpy as np
import torch

from audit_pre_receipt_motion import groups
from coach_defensive_examples import OUT as COACH,wait_for
from compare_clean_defenses import frozen_json
from fit_recovery_sequence import fit,metrics
from label_hard_recovery_counterfactuals import OUT as LABELS
from learn_hard_defensive_examples import OUT as BASE
from match_store import load_match,save
from passing_targets import held_key
from player_context import ACTION_KEYS
from play_crowded_warning import read
from recovery_examples import UNIT,MIRROR,transition
from recovery_sequence import preference
from same_position_recovery import inputs,estimates

OUT=LABELS/"student"


def data(stage):
    examples=[]
    for p in groups()[stage]:
        wait_for(LABELS/stage/p.name)
        labels=read(LABELS/stage/p.name)
        rows=load_match(p)["decisions"]
        for r in labels:
            i=r["tick"];s=rows[i]["state"];age=i-transition(rows,i)
            key=r["button"] if r["button"] in UNIT else held_key(s) if r["button"] in ("5","r","R") else None
            if not key:continue
            x,prior,flip=inputs(s,age)
            examples.append((x,prior,ACTION_KEYS.index(MIRROR[key] if flip else key),int(p.stem[6:])))
    x,p,y,seeds=zip(*examples)
    return np.array(x,dtype=np.float32),np.stack(p),np.array(y),np.array(seeds)


def behavior(stage,params):
    cases={(r["seed"],r["tick"]):r for r in read(COACH/(stage+"-outcomes.json"))}
    totals={k:Counter() for k in ("current","factual","filtered")};suppressed=retained=0
    examples=[]
    for path in groups()[stage]:
        rows=load_match(path)["decisions"];seed=int(path.stem[6:])
        for r in read(BASE/stage/path.name.replace("match-","seed-"))["records"]:
            i=r["tick"];s=rows[i]["state"];z=cases.pop((seed,i))
            original=z["current"] if z["current"] in UNIT else held_key(s)
            ranking=estimates(s,0,params)
            allowed=ranking[z["alternative"]]>=ranking.get(original,min(ranking.values())-1)
            picked=z["first"] if allowed else z["current"]
            retained+=picked!=z["current"]
            suppressed+=picked!=z["first"]
            for k,button in (("current",z["current"]),("factual",z["first"]),("filtered",picked)):
                totals[k].update(z["returns"][button])
            examples.append(dict(seed=seed,tick=i,allowed=allowed,old=z["first"],filtered=picked))
    assert not cases
    save(OUT/(stage+"-decisions.json"),examples)
    a,b,c=totals.values()
    return dict(suppressed=suppressed,retained=retained,metrics=totals,passed=bool(suppressed>=5 and retained>=5 and
        c["ga"]<=min(a["ga"],b["ga"]) and c["gf"]-c["ga"]>=max(a["gf"]-a["ga"],b["gf"]-b["ga"]) and (
            c["ga"]<a["ga"] or c["box"]<a["box"])))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    frozen_json(OUT/"design.json",dict(method="Use only the first forty training matches with exact shadow labels. Keep directional actions; convert idle and sprint to their held direction only when known. Mirror states by field side, keep defender/ball/opponent velocity and nearby cover. Select 8, 16 or 28 epochs by cross-entropy on eight fixed whole games from these forty, then refit on all forty. Compare predictions to the projected interception heading on two other forty-game cohorts. Gate only the first factual context: keep the original planned button if the student favors its effective heading. Subsequent buttons use the factual context. Require improved direction accuracy on both groups and fewer conceded or central entries on the final group without worse goals against or goal difference than both original policies."))
    torch.set_num_threads(1)
    train=data("first")
    ids=sorted(set(train[-1]));assert len(ids)==40
    val=np.isin(train[-1],ids[::5])
    ls={}
    for epochs in (8,16,28):
        model=fit([a[~val] for a in train],epochs)
        ls[epochs]=metrics(preference(train[0][val],train[1][val],model),train[2][val])["nll"]
    epochs=min(ls,key=ls.get);model=fit(train,epochs)
    save(OUT/"model.json",{k:v.tolist() for k,v in model.items()})
    evaluations={}
    for stage in ("screen","second"):
        x,prior,y,seeds=data(stage)
        assert not set(seeds).intersection(ids)
        earlier=metrics(prior,y);student=metrics(preference(x,prior,model),y)
        result=behavior(stage,model)
        evaluations[stage]=dict(intercept=earlier,student=student,policy=result)
        print(stage,evaluations[stage],flush=True)
    good=all(v["student"]["correct"]>v["intercept"]["correct"] for v in evaluations.values())
    save(OUT/"report.json",dict(train=len(train[2]),epochs=epochs,validation=ls,groups=evaluations,
        advanced=bool(good and evaluations["second"]["policy"]["passed"])))


if __name__=="__main__":main()
