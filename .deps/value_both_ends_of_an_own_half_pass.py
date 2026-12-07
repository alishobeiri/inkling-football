"""Estimate goals for and against after a pass in our half and validate by whole Hard matches."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from fit_clean_win_value import probability
from fit_crowded_regain_warning import fixtures as older_games
from hard_evals import check,read,signature
from identify_vulnerable_outlet_passes import BASE,OUT as RISK
from match_store import load_match,save
from replay_box_entry_choices import fixtures
from short_pass_projection import projected
from shot_preparation import M,metres


OUT=RISK/"thirty-second-goal-difference"
WINDOW=300


def cover(s):
    ball=metres(s["ball"])
    n=s["active"]
    home=(-M,0)
    own=[projected(s,"ours",j,4) for j,on in enumerate(s["ours_active"]) if on and j not in (0,n)]
    opponents=[projected(s,"theirs",j,4) for j,on in enumerate(s["theirs_active"]) if on and j!=0]
    near=sorted(own,key=lambda p:dist(p,ball))
    threat=min(opponents,key=lambda p:dist(p,home))
    advance=max(p[0] for p in own)
    support=min((dist(p,ball) for p in own if p[0]<ball[0]),default=60.)
    return [sum(p[0]<ball[0] for p in own),sum(p[0]<ball[0] for p in opponents),
            sum(p[0]>0 for p in own),support,dist(near[0],ball),dist(near[1],ball),advance-ball[0],
            dist(threat,home),min(dist(threat,p) for p in own),M+metres(s["ours"][0])[0],
            float(s["score"][0]>s["score"][1]),float(s["score"][0]==s["score"][1])]


def extract(job):
    group,path=job
    dest=OUT/group/path.name
    source=RISK/group/path.name
    stamp=signature(source)
    if dest.exists():
        data=read(dest)
        check(data["outlets"]==stamp and data["match"]==signature(path),"Changed match or outlet examples")
        return data["examples"]
    original=read(source)
    check(original["source"]==signature(path),"Mismatched passing archive")
    g=load_match(path);rows=g["decisions"]
    scores=[r["state"]["score"] for r in rows]+[g["final_state"]["score"]]
    cases=[]
    for e in original["examples"]:
        i=e["tick"];s=rows[i]["state"]
        end=min(len(rows),i+WINDOW)
        cases.append(dict(seed=g["seed"],tick=i,exposure=(end-i)/WINDOW,x=e["x"],cover=cover(s),
                          goals=[b-a for a,b in zip(scores[i],scores[end],strict=True)]))
    save(dest,dict(outlets=stamp,match=original["source"],examples=cases))
    return cases


def vectors(x,defense,risk):
    estimated=np.asarray(probability(x,risk["model"])).reshape(-1,1)
    f=x[:,:BASE]
    return dict(field=f,turnover=np.column_stack((f,estimated)),both_ends=np.column_stack((x,estimated,defense)))


def fit_counts(x,y,exposure,penalty):
    mu=x.mean(axis=0);sd=np.maximum(.08,x.std(axis=0))
    z=np.column_stack((np.ones(len(y)),np.clip((x-mu)/sd,-4,4)))
    w=np.zeros(z.shape[1]);w[0]=np.log(y.sum()/exposure.sum())
    reg=np.eye(len(w))*penalty;reg[0,0]=0
    def loss(weights):
        eta=z@weights
        return (exposure*np.exp(np.clip(eta,-30,30))-y*eta).sum()+.5*weights@reg@weights
    for _ in range(35):
        pred=exposure*np.exp(np.clip(z@w,-30,30))
        direction=np.linalg.solve(z.T@(pred[:,None]*z)+reg,z.T@(pred-y)+reg@w)
        step=1.
        before=loss(w)
        while loss(w-step*direction)>before and step>1e-6:
            step*=.5
        w-=step*direction
        if np.max(np.abs(step*direction))<1e-6:
            break
    return dict(mean=mu.tolist(),scale=sd.tolist(),weights=w.tolist(),penalty=penalty)


def expected(x,head,exposure):
    z=np.clip((np.asarray(x)-head["mean"])/head["scale"],-4,4)
    w=np.asarray(head["weights"])
    return exposure*np.exp(np.clip(w[0]+z@w[1:],-12,4))


def poisson(pred,y):
    return pred-y*np.log(np.maximum(pred,1e-12))


def assess(pred,y):
    net=pred[:,0]-pred[:,1];actual=y[:,0]-y[:,1]
    return dict(poisson=poisson(pred,y).mean(axis=0).tolist(),net_mse=float(np.mean((net-actual)**2)),
                expected=pred.sum(axis=0).tolist(),actual=y.sum(axis=0).tolist())


def main():
    old=older_games();cur=fixtures()
    groups=dict(train=old["train"],tune=old["tune"],earlier=old["held"],public=cur["public"],archived=cur["archived"])
    check(len({p.name for ps in groups.values() for p in ps})==sum(map(len,groups.values()))==340,"Shared Hard fixture")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),risk=signature(RISK/"estimates.json"),
        method="Use every original open-play own-half pass request, including requests that never physically "
        "release. Predict the actual goals scored and conceded in the next 30 seconds including stoppages, or "
        "up to full time. Fit two regularized Poisson heads on 120 games with exposure for the remaining time; "
        "choose penalties separately on 40 others. Compare to field position, passer, rival proximity, pass type, "
        "and the same model augmented only with four-second turnover risk. Require lower net goal-difference MSE "
        "than both comparators in each held-out group of 80, 40 and 60, plus pooled improvement on the separate "
        "scoring and concession likelihoods versus both. Observational predictions cannot establish the effect "
        "of changing a button."))
    pools={};models={};reports={}
    risk=read(RISK/"estimates.json")["passing"]
    for group,paths in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            rs=[e for part in pool.map(extract,[(group,p) for p in paths]) for e in part]
        y=np.asarray([e["goals"] for e in rs]);weights=np.asarray([e["exposure"] for e in rs])
        inputs=vectors(np.array([e["x"] for e in rs]),np.array([e["cover"] for e in rs]),risk)
        if group=="train":
            pools={k:[[fit_counts(x,y[:,j],weights,r) for r in (10,40,160,640)] for j in range(2)] for k,x in inputs.items()}
            continue
        if group=="tune":
            for k,x in inputs.items():
                models[k]=[min(candidates,key=lambda h:poisson(expected(x,h,weights),y[:,j]).mean())
                           for j,candidates in enumerate(pools[k])]
            frozen_json(OUT/"models.json",models)
        forecasts={k:np.stack([expected(x,h,weights) for h in models[k]],axis=1) for k,x in inputs.items()}
        results={k:assess(p,y) for k,p in forecasts.items()}
        net=y[:,0]-y[:,1]
        packets={}
        seeds=np.asarray([e["seed"] for e in rs])
        for label in ("field","turnover"):
            def err(k):
                p=forecasts[k]
                return (p[:,0]-p[:,1]-net)**2
            diff=err("both_ends")-err(label)
            ids=np.unique(seeds)
            counts=np.array([(seeds==s).sum() for s in ids])
            sums=np.array([diff[seeds==s].sum() for s in ids])
            picks=np.random.default_rng(3380).integers(0,len(ids),(1500,len(ids)))
            packets[label]=np.quantile(sums[picks].sum(axis=1)/counts[picks].sum(axis=1),[.025,.975]).tolist()
        reports[group]=dict(games=len(paths),requests=len(rs),scores=results,net_mse_difference_95_by_seed=packets)
        save(OUT/(group+"-report.json"),reports[group])
        print(group,len(rs),y.sum(axis=0).tolist(),{k:round(d["net_mse"],5) for k,d in results.items()},flush=True)
    held=[reports[k] for k in ("earlier","public","archived")]
    def pooled(k):
        return sum(d["requests"]*np.array(d["scores"][k]["poisson"]) for d in held)/sum(d["requests"] for d in held)
    passed=all(all(d["scores"]["both_ends"]["net_mse"]<d["scores"][k]["net_mse"] for d in held)
               and np.all(pooled("both_ends")<pooled(k)) for k in ("field","turnover"))
    save(OUT/"decision.json",dict(test_actions=bool(passed),pooled_poisson={k:pooled(k).tolist() for k in models}))


if __name__=="__main__":
    main()
