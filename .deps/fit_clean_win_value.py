"""Estimate the probability of finishing with a clean win from score, clock and observable play."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
import json

import numpy as np

from audit_central_receivers import STUDY
from compare_clean_defenses import frozen_json
from fit_incoming_receiver import sources
from match_store import load_match,save
from play_compared_runs import OUT as COMPARED
from receipt_field_value import features as field

OUT=STUDY/"clean-win-value"


def clock_features(gf,steps_left):
    remaining=min(1,max(0,steps_left/3000))
    clock=[remaining,sqrt(remaining),remaining**2,float(gf>0),min(4,gf)/4]
    clock.extend(float(gf>0)*v for v in (remaining,sqrt(remaining),remaining**2))
    return clock


def features(state):
    return clock_features(state["score"][0],state["steps_left"])+field(state)


def examples(path):
    g=load_match(path);rows=g["decisions"];target=int(g["score"][0]>0 and g["score"][1]==0)
    result=[]
    for i in range(g["seed"]%20,len(rows),20):
        s=rows[i]["state"]
        if s["score"][1]:break
        result.append((features(s),target))
    return g["seed"],result


def matrix(runs):
    return np.array([x for rs in runs.values() for x,_ in rs]),np.array([y for rs in runs.values() for _,y in rs])


def fit(x,y,dimension,penalty):
    x=x[:,:dimension];mu=x.mean(0);scale=np.maximum(.08,x.std(0))
    z=np.column_stack((np.ones(len(x)),np.clip((x-mu)/scale,-4,4)))
    reg=np.eye(z.shape[1])*penalty;reg[0,0]=0
    def obj(w):
        a=z@w
        return (np.logaddexp(0,a)-y*a).sum()+.5*w@reg@w
    w=np.zeros(z.shape[1]);w[0]=np.log(y.mean()/(1-y.mean()))
    for _ in range(30):
        p=1/(1+np.exp(-np.clip(z@w,-35,35)))
        grad=z.T@(p-y)+reg@w
        h=z.T@((p*(1-p))[:,None]*z)+reg
        direction=np.linalg.solve(h,grad);step=1;before=obj(w)
        while obj(w-step*direction)>before and step>1.e-6:step*=.5
        w-=step*direction
        if np.max(abs(step*direction))<1.e-6:break
    return dict(mean=mu.tolist(),scale=scale.tolist(),bias=float(w[0]),weights=w[1:].tolist(),
                dimension=dimension,penalty=penalty)


def probability(x,h):
    z=np.clip((np.asarray(x)[...,:h["dimension"]]-h["mean"])/h["scale"],-4,4)
    return 1/(1+np.exp(-np.clip(z@h["weights"]+h["bias"],-35,35)))


def value(s,h):
    if s["score"][1]:return 0.
    if s["steps_left"]<=0:return float(s["score"][0]>0)
    return float(probability(features(s),h))


def assess(x,y,h):
    p=probability(x,h)
    return dict(states=len(y),observed=float(y.mean()),forecast=float(p.mean()),brier=float(((y-p)**2).mean()))


def paired(h,score=value):
    arms=[(STUDY/"full-matches","warning"),(STUDY/"opening-tactics/prospective","option"),(COMPARED,"warning")]
    results=[];counts=Counter()
    for root,arm in arms:
        for alt in sorted(root.glob("screen-*/"+arm+"/match-*.json")):
            games=[load_match(p) for p in (alt.parent.parent/"current"/alt.name,alt)]
            a,b=[g["decisions"] for g in games]
            i=next((i for i,(u,v) in enumerate(zip(a,b)) if u["reply"]!=v["reply"]),None)
            if i is None:continue
            assert a[i]["state"]==b[i]["state"]
            j=min(i+300,len(a)-1)
            d=score(b[j]["state"],h)-score(a[j]["state"],h)
            c=[int(g["score"][0]>0 and g["score"][1]==0) for g in games]
            label=c[1]-c[0]
            same_score=a[j]["state"]["score"]==b[j]["state"]["score"]
            results.append(dict(seed=games[0]["seed"],study=root.parent.name,tick=i,change=d,terminal_delta=label,same_score=same_score))
            if label:counts.update(different_outcome=1)
            if label and abs(d)>1.e-8:
                counts.update(decisive=1,correct=(label*d)>0)
                if same_score:counts.update(same_score_ranked=1,same_score_correct=(label*d)>0)
    return dict(different_openings=len(results),decisive=counts,all=results)


def fixture_groups():
    known=sources();all_paths=[p for ps in known.values() for p in ps]
    for verified in COMPARED.glob("screen-*/current/verified-decisions.json"):
        for r in json.loads(verified.read_text()):
            assert r["verified_decisions"]==3001
            all_paths.append(verified.parent/f"match-{r['seed']}.json")
    all_paths=sorted(all_paths,key=lambda p:int(p.stem[6:]))
    assert len(all_paths)==len({p.name for p in all_paths})==360
    return {"train":all_paths[:160],"select":all_paths[160:200],"held":all_paths[200:]}


def main():
    OUT.mkdir(exist_ok=True);groups=fixture_groups()
    frozen_json(OUT/"design.json",dict(groups={g:[p.name for p in ps] for g,ps in groups.items()},
        method="Estimate the eventual clean-win chance at every twentieth live state before the first concession. Once the opponent scores the clean-win value is exactly zero. Fit clock and scoreboard alone, then add pitch position, movement, pressure and possession. Tune the choice on forty separate matches and compare on 160 unseen matches. Independently check whether the change in value thirty seconds after a first differing button ranks actual clean-win outcomes in three disjoint paired full-match studies."))
    with ProcessPoolExecutor(4) as pool:runs={k:dict(pool.map(examples,ps)) for k,ps in groups.items()}
    arrays={k:matrix(rs) for k,rs in runs.items()};x,y=arrays["train"]
    clock=fit(x,y,8,12)
    models=[clock,*[fit(x,y,x.shape[1],p) for p in (12,60,180)]]
    model=min(models,key=lambda m:assess(*arrays["select"],m)["brier"])
    frozen_json(OUT/"model.json",model)
    reports={g:dict(clock=assess(a,b,clock),selected=assess(a,b,model),
        constant_brier=float(((b-y.mean())**2).mean())) for g,(a,b) in arrays.items()}
    comparison=paired(model)
    save(OUT/"pairs.json",comparison["all"])
    save(OUT/"report.json",dict(groups=reports,dimension=model["dimension"],paired={k:v for k,v in comparison.items() if k!="all"}))
    print("held",reports["held"],"paired",comparison["decisive"],flush=True)


if __name__=="__main__":main()
