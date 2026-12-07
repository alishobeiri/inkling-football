"""Learn which shirt the switch button actually selects during a threatening opponent pass."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json
import numpy as np

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from fit_incoming_receiver import OUT as FORECAST,sources
from incoming_central_pass import candidates,defensive_offer
from lead_reception import ahead, unit
from match_store import load_match,save
from shot_preparation import metres

OUT=FORECAST/"switch-shirts"


def options(rows,t,tag):
    s=rows[t]["state"];n=s["active"]
    receiver=next(c for c in candidates(rows[t-1]["state"],s) if c["shirt"]==tag["receiver"])
    ball=metres(s["ball"]);flight=metres(s["ball_direction"]);target=receiver["meet"]
    blocker=ahead(target,unit(-54.4-target[0],-target[1]),2.5)
    me=metres(s["ours"][n]);positions=[metres(p) for p in s["ours"]]
    old=next((r["state"]["active"] for r in reversed(rows[max(0,t-12):t]) if r["state"]["active"]!=n),-1)
    recent=sum(r["reply"]=="w" for r in rows[max(0,t-8):t])
    gaps=[dist(p,ball) for p in positions]
    result=[]
    for j,p in enumerate(positions):
        if not s["ours_active"][j]:continue
        v=metres(s["ours_direction"][j]);y_sign=1 if ball[1]>=0 else -1
        near=dist(p,blocker)
        features=[j==n,j==0,j==old,j==tag["nearest"],recent,near,gaps[j],dist(p,target),dist(p,me),
            dist(ahead(p,v,3),ahead(ball,flight,3)),dist(ahead(p,v,5),target),p[0]-ball[0],
            (p[1]-ball[1])*y_sign,p[0]-me[0],(p[1]-me[1])*y_sign,ball[0],abs(ball[1]),me[0],abs(me[1]),
            s["ours_roles"][j] in (1,2,3),sum(g<gaps[j] for g in gaps),int(gaps[n]>6)]
        result.append(dict(shirt=j,x=features,lane=round(near,2),ball=round(gaps[j],2)))
    return result


def label(job):
    from football_loop import state
    group,path=job;dest=OUT/group/path.name
    if dest.exists():return json.loads(dest.read_text())
    model=json.loads((FORECAST/"model.json").read_text())
    game=load_match(path);rows=game["decisions"];events={}
    for t in range(1,len(rows)-1):
        row=rows[t]
        if row["state"]["score"][1]:break
        m=defensive_offer(rows,t,row["reply"],model)
        if m and m[1]["kind"]=="switch":events[t]=m[1]
    records=[]
    if events:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                obs=env.reset()[0]
                for t,row in enumerate(rows[:max(events)+1]):
                    if t in events:
                        assert state(obs,12,game["features"])==row["state"]
                        snap=env.get_state();new=env.step(ids[keys["w"]])[0][0]
                        observed=int(new["active"])
                        env.set_state(snap)
                        records.append(dict(seed=game["seed"],t=t,actual=observed,active=row["state"]["active"],
                            nearest=events[t]["nearest"],options=options(rows,t,events[t])))
                    obs=env.step(ids[row["action"]])[0][0]
                    if t in events:assert state(obs,12,game["features"])==rows[t+1]["state"]
            finally:env.close()
    save(dest,records);return records


def fit_shirts(records):
    values=np.asarray([o["x"] for r in records for o in r["options"]],dtype=float)
    mean=values.mean(axis=0);scale=np.maximum(.12,values.std(axis=0))
    x=np.zeros((len(records),11,len(mean)));eligible=np.zeros(x.shape[:2],dtype=bool)
    y=np.array([r["actual"] for r in records]);indices=np.arange(len(records))
    for i,r in enumerate(records):
        for o in r["options"]:
            j=o["shirt"];eligible[i,j]=True;x[i,j]=np.clip((o["x"]-mean)/scale,-3,3)
    assert np.all(eligible[indices,y])
    def loss(weights):
        logits=np.where(eligible,x@weights,-1e4);top=logits.max(axis=1,keepdims=True)
        masses=np.exp(logits-top);p=masses/masses.sum(axis=1,keepdims=True)
        cost=np.mean(np.log(masses.sum(axis=1))+top[:,0]-logits[indices,y])+.01*np.dot(weights,weights)
        p[indices,y]-=1
        gradient=np.einsum("ij,ijk->k",p,x)/len(y)+.02*weights
        return cost,gradient
    weights=np.zeros(x.shape[-1])
    for _ in range(250):
        cost,gradient=loss(weights);step=1.
        while loss(weights-step*gradient)[0]>cost and step>1.e-6:step*=.5
        weights-=step*gradient
        if np.max(np.abs(step*gradient))<1.e-5:break
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=weights.tolist())


def forecast(choices,model):
    x=np.array([o["x"] for o in choices],dtype=float)
    logits=np.clip((x-model["mean"])/model["scale"],-3,3)@model["weights"]
    p=np.exp(logits-logits.max());p/=p.sum()
    i=int(p.argmax());return choices[i],float(p[i])


def assess(records,model,cut):
    c=Counter()
    for r in records:
        choices=r["options"];winner,confidence=forecast(choices,model);n=winner["shirt"]
        close=min(choices,key=lambda a:a["ball"])["shirt"]
        correct=n==r["actual"]
        c.update(cases=1,predicted_correct=correct,nearest_ball_correct=close==r["actual"],
            nearest_lane_correct=r["nearest"]==r["actual"],unchanged=r["actual"]==r["active"])
        if n==r["nearest"] and confidence>=cut:
            c.update(recommendations=1,recommendations_correct=correct)
    return c


def main():
    OUT.mkdir(exist_ok=True);groups=sources()
    frozen_json(OUT/"design.json",dict(groups={g:[p.name for p in ps] for g,ps in groups.items()},
        method="For each potential switch before a predicted open central reception, restore the simulator, press the native switch button once, and read the actually controlled shirt one tick later. Verify the original transition from the same snapshot. Fit a player ranking on 160 fixtures, choose a confidence cutoff on 80 and test on 80 others. Nearest means the nearest outfielder to the projected goal-side blocking point."))
    data={}
    with ProcessPoolExecutor(4) as pool:
        for g,ps in groups.items():
            (OUT/g).mkdir(exist_ok=True)
            data[g]=[r for rs in pool.map(label,[(g,p) for p in ps]) for r in rs]
    model=fit_shirts(data["train"])
    cuts=[]
    for cut in (.3,.4,.5,.6,.7,.8):
        a=assess(data["tune"],model,cut)
        if a["recommendations"]>=15 and a["recommendations_correct"]>=.8*a["recommendations"]:
            cuts.append((a["recommendations"],cut))
    cut=max(cuts)[1] if cuts else None
    stats={g:assess(rs,model,cut if cut is not None else 1.1) for g,rs in data.items()}
    held=stats["held"];passed=bool(cut is not None and held["recommendations"]>=15 and held["recommendations_correct"]>=.8*held["recommendations"])
    frozen_json(OUT/"model.json",dict(model=model,cut=cut))
    save(OUT/"report.json",dict(groups=stats,cut=cut,qualified=passed))
    print("switch forecast",passed,cut,json.dumps(held),flush=True)


if __name__=="__main__":main()
