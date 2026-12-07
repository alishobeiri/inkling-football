"""Estimate whether a warned attack actually scores, using only pre-shot observations."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
import json
import numpy as np
from compare_clean_defenses import frozen_json
from compare_predicted_shot_matches import OUT as MATCHES
from forecast_native_shots import OUT as SHOTS,events,fit,scores
from match_store import load_match,save
from probe_moving_short_target import paths
from shot_preparation import M,facts,metres
from trace_native_concessions import source

OUT=SHOTS/"scoring-danger"

def more(s):
    r=s["possession"][1];bx,by=metres(s["theirs"][r]);keeper=metres(s["ours"][0])
    defenders=[metres(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j and on]
    def line_to(y):
        dx,dy=-M-bx,y-by;length=max(.01,hypot(dx,dy));u,v=dx/length,dy/length
        gaps=[]
        for x,q in defenders:
            x-=bx;q-=by;depth=x*u+q*v
            if 0<depth<length:gaps.append(abs(x*v-q*u))
        kg=abs((keeper[0]-bx)*v-(keeper[1]-by)*u)
        return min(gaps,default=15),kg
    a,b=sorted((line_to(-3),line_to(3)),key=lambda pair:pair[1])
    n=s["active"];mx,my=metres(s["ours"][n]);mu,mv=metres(s["ours_direction"][n])
    u,v=metres(s["theirs_direction"][r]);d=max(.01,dist((bx,by),(mx,my)))
    goal=(bx+M,by);gd=max(.01,hypot(*goal))
    return [*a,*b,max(min(q[0],q[1]) for q in (a,b)),(mx-bx)*(-goal[0]/gd)+(my-by)*(-goal[1]/gd),
            ((bx-mx)*(mu-u)+(by-my)*(mv-v))/d,min(dist(keeper,p) for p in defenders),abs(keeper[1]),s["score"][0]-s["score"][1]]

def sample(p):
    g=load_match(p);rows=g["decisions"]+[dict(state=g["final_state"])];xs=[];meta=[]
    for i in range(len(rows)-1):
        q=facts(rows,i)
        if q is None:continue
        xs.append(q);meta.append([g["seed"],i,rows[i]["state"]["possession"][1],-1])
    if not xs:return []
    model=json.loads((SHOTS/"model.json").read_text());strength=scores(np.asarray(xs),model)
    warnings=events(np.asarray(meta),strength,model["cut"])
    by_tick={int(a[1]):(q,float(k)) for a,q,k in zip(meta,xs,strength)}
    result=[]
    for e in warnings:
        i=e["tick"];s=rows[i]["state"];q,k=by_tick[i];saved=0;goal=False
        for z in rows[i+1:i+41]:
            a=z["state"]
            if a["score"]!=s["score"]:
                goal=a["score"][1]>s["score"][1];break
            if a["mode"]!="normal":break
            saved=saved+1 if a["possession"][0]==0 else 0
            if saved>=3:break
        result.append((q+more(s)+[k],int(goal),g["seed"],i,k))
    return result

def files(stage):
    if stage in ("archive_a","archive_b"):return paths(stage)
    if stage=="full_test":return sorted((MATCHES/"development/medium/usual").glob("match-*.json"))
    return sorted(source(stage).glob("match-*.json"))

def batch(stage):
    dest=OUT/(stage+".npz")
    if not dest.exists():
        with ProcessPoolExecutor(max_workers=4) as pool:data=[r for g in pool.map(sample,files(stage)) for r in g]
        x,y,seed,tick,shot=map(np.asarray,zip(*data));np.savez_compressed(dest,x=x,y=y,seed=seed,tick=tick,shot=shot)
    with np.load(dest) as a:return dict(a)

def assess(d,pred,cut):
    keep=pred>=cut;goal=d["y"]>0
    return dict(eligible=len(keep),all_scoring_warnings=int(goal.sum()),selected=int(keep.sum()),scored=int((keep&goal).sum()),
                precision=float((keep&goal).sum()/max(1,keep.sum())))

def boundary(d,pred):
    candidates=[]
    for cut in np.unique(np.quantile(pred,np.linspace(.45,.9,91))):
        m=assess(d,pred,cut)
        if .1<=m["selected"]/len(pred)<=.35:
            candidates.append((m["precision"],m["scored"],cut))
    return float(max(candidates)[2])

def main():
    OUT.mkdir(exist_ok=True)
    groups=("archive_a","archive_b","official","test_new","full_test")
    frozen_json(OUT/"design.json",dict(method="Use 190 older medium fixtures to fit the risk of conceding within four seconds of an on-ball shot warning, before a restart or three consecutive ticks of regained control. Use the other 190 historical fixtures to choose a cutoff retaining 10–35% of warnings with highest goal precision. Compare to keeping only the strongest shot predictions, selected by the same procedure. Include the two prior held-out groups and the 20 most recent full-match controls as tests, with no overlap. For a passing result require at least five true scoring warnings on the two main held-out groups, higher precision than unfiltered warnings in each, and pooled precision at least as high as the shot-only selection. Evaluate counterfactual effects separately; danger labels alone cannot justify a new policy.",groups={s:[p.name for p in files(s)] for s in groups}))
    data={s:batch(s) for s in groups};tr=data["archive_a"];tune=data["archive_b"]
    model=fit(tr["x"],tr["y"]);cut=boundary(tune,scores(tune["x"],model));base=boundary(tune,tune["shot"])
    reports={}
    for s,d in data.items():
        pr=scores(d["x"],model);which=np.where(pr>=cut)[0]
        reports[s]=dict(goal_risk=assess(d,pr,cut),shot_risk=assess(d,d["shot"],base))
        save(OUT/(s+"-warnings.json"),[dict(seed=int(d["seed"][i]),tick=int(d["tick"][i]),scored=int(d["y"][i])) for i in which])
    hold=[reports[s] for s in ("official","test_new")]
    totals={k:(sum(h[k]["scored"] for h in hold),sum(h[k]["selected"] for h in hold)) for k in ("shot_risk","goal_risk")}
    a,b=totals["goal_risk"],totals["shot_risk"]
    passed=a[0]>=5 and all(h["goal_risk"]["precision"]>h["goal_risk"]["all_scoring_warnings"]/h["goal_risk"]["eligible"] for h in hold) and a[0]/max(1,a[1])>=b[0]/max(1,b[1])
    save(OUT/"model.json",dict(**model,cut=cut));save(OUT/"validation.json",dict(passed=passed,cut=cut,shot_control_cut=base,reports=reports))
    print(passed,{s:reports[s] for s in groups[2:]},flush=True)

if __name__=="__main__":main()
