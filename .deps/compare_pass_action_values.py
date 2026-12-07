"""Compare estimates of pass action value on identical positions and untouched fixtures."""
from collections import defaultdict
import json
import sys
import numpy as np

from compare_clean_defenses import frozen_json
from fit_outlet_continuation import OUT
from forecast_native_shots import fit
from match_store import save
from outlet_value import forecast
from pass_action_value import action_vectors, probabilities
from passing_target_comparison import probability
from replay_outlet_afterstates import files
from replay_outlet_value import OUT as BASE

TRAIN = ("training_early","training_later","development","keeper_train")
TUNE = ("confirmation","test_new","keeper_hold")


def cases(stages):
    value = json.loads((OUT/"continuation.json").read_text())
    reserved=set(value["training"]+value["validation"])
    rows=[]
    for stage in stages:
        for p in files(stage):
            assert p.stem not in reserved
            for r in json.loads((OUT/stage/p.name.replace("match-","seed-")).read_text())["records"]:
                for o in r["options"]:
                    o["keeper"]=r["keeper"]
                    o["td"]=(o["early"] if any(o["early"]) else [
                        probability(dict(vector=z),m) for z,m in zip(o["state"],value["models"],strict=True)])
                    # Two independently learned rare-event probabilities can overlap at extremes.
                    if sum(o["td"])>1:o["td"]=[y/sum(o["td"]) for y in o["td"]]
                rows.append(r)
    return rows


def fit_model(groups, alpha, relative, pass_types=False):
    x = np.asarray([v for r in groups for v in action_vectors(r["options"],relative,pass_types)])
    y = np.asarray([[alpha*b+(1-alpha)*a for a,b in zip(o["y"][:2],o["td"])]
                    for r in groups for o in r["options"]])
    # The two mutually exclusive events are first goal for and first goal against.
    # Soft labels require weighting conditional samples by their remaining mass.
    model = dict(relative=relative,pass_types=pass_types,bootstrap_weight=alpha,goals_for=fit(x,y[:,0]))
    model["concede_without_scoring"] = weighted_fit(x,y[:,1],1-y[:,0])
    return model


def weighted_fit(x, positive, weight):
    keep=weight>1e-8
    x,positive,weight=x[keep],positive[keep],weight[keep]
    mean=x.mean(axis=0);scale=x.std(axis=0).clip(.08)
    z=np.column_stack([np.ones(len(x)),np.clip((x-mean)/scale,-6,6)])
    total=weight.sum();p=positive.sum()/total
    w=np.zeros(z.shape[1]);w[0]=np.log(p/(1-p))
    reg=np.eye(len(w))*.001;reg[0,0]=0
    def loss(v):
        a=z@v
        return (weight@np.logaddexp(0,a)-positive@a)/total+.5*v@reg@v
    for _ in range(60):
        prob=1/(1+np.exp(-np.clip(z@w,-30,30)))
        grad=z.T@(weight*prob-positive)/total+reg@w
        if np.max(np.abs(grad))<1e-7:break
        hess=(z.T*(weight*prob*(1-prob)))@z/total+reg
        step=np.linalg.solve(hess,grad);rate=1.
        while loss(w-rate*step)>loss(w)-1e-4*rate*grad@step:
            rate*=.5
            assert rate>1e-9
        w-=rate*step
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist())


def predictions(r,model):
    options=r["options"]
    if model=="nearest":
        return [-o["length"] for o in options],None
    if model=="state_at_three_seconds":
        preds=[dict(score=o["td"][0],concede=o["td"][1]) for o in options]
    elif "goals_for" in model:
        preds=probabilities(options,model)
    else:
        preds=[forecast(o["x"],model) for o in options]
    return [p["score"]-p["concede"] for p in preds],preds


def evaluate(groups,model):
    total=np.zeros(4,int);errors=[];chosen=[];picks=defaultdict(list)
    for r in groups:
        values,preds=predictions(r,model)
        idx=max(range(len(values)),key=lambda j:(values[j],-r["options"][j]["shirt"]))
        o=r["options"][idx];total+=o["y"];chosen.append((o["aim"],o.get("kick","p")))
        picks[r["seed"]].append(o["y"][0]-o["y"][1])
        if preds:
            errors.extend([(p["score"]-a["y"][0])**2+(p["concede"]-a["y"][1])**2 for p,a in zip(preds,r["options"])])
    stats=dict(zip(("scored","conceded","lost","progressed"),map(int,total)))
    stats.update(net=int(total[0]-total[1]),brier=float(np.mean(errors)) if errors else None)
    return stats,chosen,picks


def train():
    frozen_json(OUT/"selection-rule.json",dict(weights=[0,.5,1],relative=[False,True],rule=
        "Select by net goals actually realized by the top receiver on development seeds, then fewer goals conceded, then sum of goal probability Brier scores. Test once on fresh seeds against nearest and prior score. Advance to matched full games only if the new top receiver beats both on net and concedes no more than either. The three-second state itself is a retrospective reference, unavailable at decision time."))
    train,dev=cases(TRAIN),cases(TUNE)
    assert not {r["seed"] for r in train}&{r["seed"] for r in dev}
    scores={};models={}
    for alpha in (0,.5,1):
        for relative in (False,True):
            name=f"afterstate-{alpha}-relative-{relative}"
            models[name]=fit_model(train,alpha,relative)
            scores[name]=evaluate(dev,models[name])[0]
    best=max(scores,key=lambda k:(scores[k]["net"],-scores[k]["conceded"],-scores[k]["brier"]))
    save(OUT/"frozen-score.json",dict(name=best,model=models[best],development=scores,
         training_seeds=sorted({r["seed"] for r in train}),selection_seeds=sorted({r["seed"] for r in dev})))
    print("Selected",best,scores,flush=True)


def report(groups,models):
    counts={};choices={};events={}
    for name,model in models.items():
        counts[name],choices[name],events[name]=evaluate(groups,model)
    keys=sorted(events["candidate"])
    rng=np.random.default_rng(3756);sample=rng.integers(0,len(keys),(5000,len(keys)))
    comparisons={}
    for name in ("prior","nearest"):
        blocks=np.asarray([[sum(events["candidate"][s])-sum(events[name][s]),len(events[name][s])] for s in keys])
        draws=blocks[sample].sum(axis=1)
        comparisons[name]=dict(changed=sum(a!=b for a,b in zip(choices["candidate"],choices[name])),
            net_per_100=100*blocks[:,0].sum()/blocks[:,1].sum(),
            interval=np.quantile(100*draws[:,0]/draws[:,1],[.025,.975]).tolist())
    a=counts["candidate"]
    passed=all(a["net"]>counts[k]["net"] and a["conceded"]<=counts[k]["conceded"] for k in ("prior","nearest"))
    return dict(matches=len(keys),positions=len(groups),passes=sum(len(r["options"]) for r in groups),
                counts=counts,compared=comparisons,passed=passed)


def validate():
    candidate=json.loads((OUT/"frozen-score.json").read_text())
    fresh=cases(("fresh",));ids={r["seed"] for r in fresh}
    assert not ids.intersection(candidate["training_seeds"]+candidate["selection_seeds"])
    assert len(ids)==len(files("fresh"))==40
    prior=json.loads((BASE/"selected-model.json").read_text())
    assert not {f"match-{s}" for s in ids}.intersection(prior["training_matches"]+prior["historical_matches"])
    models=dict(candidate=candidate["model"],prior=prior["model"],nearest="nearest",
                state_at_three_seconds="state_at_three_seconds")
    result=report(fresh,models)
    for role in ("keeper","outfield"):
        subset=[r for r in fresh if r["keeper"]==(role=="keeper")]
        if subset:result[role]=report(subset,models)
    save(OUT/"fresh-result.json",result)
    print("Fresh",result["positions"],result["counts"],result["compared"],result["passed"],flush=True)


def pass_types():
    train=cases(tuple("forms-"+s for s in TRAIN if not s.startswith("keeper")))
    dev=cases(tuple("forms-"+s for s in TUNE if not s.startswith("keeper")))
    train_ids={r["seed"] for r in train}; dev_ids={r["seed"] for r in dev}
    assert not train_ids&dev_ids
    models={str(w):fit_model(train,w,False,True) for w in (0,.5,1)}
    scores={k:evaluate(dev,m)[0] for k,m in models.items()}
    best=max(scores,key=lambda k:(scores[k]["net"],-scores[k]["conceded"],-scores[k]["brier"]))
    model=models[best]
    frozen_json(OUT/"frozen-types.json",dict(model=model,name=best,development=scores,
                training_seeds=sorted(train_ids),selection_seeds=sorted(dev_ids)))
    fresh=cases(("forms-fresh",))
    fresh_ids={r["seed"] for r in fresh}
    assert len(fresh_ids)==40 and not ((train_ids|dev_ids)&fresh_ids)
    prior=json.loads((BASE/"selected-model.json").read_text())["model"]
    short=json.loads((OUT/"frozen-score.json").read_text())["model"]
    all_counts={};choices={};events={}
    qs=[dict(r,options=[o for o in r["options"] if o["kick"]=="p"]) for r in fresh]
    for name,m,g in [("all_types",model,fresh),("prior_short",prior,qs),("new_short",short,qs),("nearest_short","nearest",qs)]:
        all_counts[name],choices[name],events[name]=evaluate(g,m)
    mix={k:sum(kind==k for _,kind in choices["all_types"]) for k in ("p","l","h")}
    sampled=np.random.default_rng(2137).integers(0,len(fresh),(5000,len(fresh)))
    intervals={}
    for m in ("prior_short","new_short","nearest_short"):
        diff=np.array([events["all_types"][r["seed"]][0]-events[m][r["seed"]][0] for r in fresh])
        intervals[m]=np.quantile(100*diff[sampled].mean(axis=1),[.025,.975]).tolist()
    save(OUT/"type-results.json",dict(positions=len(fresh),routes=sum(len(r["options"]) for r in fresh),
         counts=all_counts,actions=mix,intervals=intervals))
    print("Pass types",scores,best,all_counts,mix,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="train":train()
    elif sys.argv[1]=="types":pass_types()
    else:validate()
