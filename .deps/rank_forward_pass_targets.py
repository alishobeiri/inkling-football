"""Learn plausible receivers at request time, and measure them against the native shirt at release."""
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from math import dist as gap,hypot
import numpy as np
from audit_pre_receipt_motion import groups
from calibrate_native_pass_targets import fit
from check_pass_before_challenge import training_paths,fresh
from compare_clean_defenses import frozen_json
from fit_safe_ground_outlet import OUT as BASE
from match_store import load_match,save
from native_pass_target import dist as probabilities
from offside_attempt import initial_request
from pass_release_routes import route
from passing_targets import held_key
from play_crowded_warning import read
from probe_forward_carry_outlet import OUT as FORKS
from receipt_destinations import route_features
from shot_preparation import metres
from short_pass_projection import projected
from trace_native_concessions import scan
OUT=BASE/"native-targets"
def features(rows,i,nom):
    s=rows[i]["state"];x,m=route_features(rows,i,"6",nom);a=s["active"];pos=metres(s["ball"])
    vel=metres(s["ball_direction"]);extra=np.zeros((11,13))
    for j in np.flatnonzero(m):
        dest=projected(s,"ours",j,4);dx,dy=dest[0]-pos[0],dest[1]-pos[1];d=max(.1,hypot(dx,dy))
        room=min(gap(dest,projected(s,"theirs",q,4)) for q,on in enumerate(s["theirs_active"]) if on)
        extra[j]=[dx/d,abs(dy)/d,dx/35,abs(dy)/35,abs(d-14)/35,abs(d-25)/35,
                  (dx*vel[0]+dy*vel[1])/d,room/10,float(s["ours_roles"][j]==9),float(j==0),
                  float(j in (1,2,3,4)),float(j in (5,6,7,8)),float(a in (1,2,3,4))*dx/d]
    return np.column_stack([x,extra]),m
def samples(job):
    p,cache=job;g=load_match(p);rows=g["decisions"];out=[];ts=scan((p,cache))["touches"];times=[e["tick"] for e in ts]
    for i,r in enumerate(rows[:-18]):
        s=r["state"];n=s["active"];h=held_key(s)
        if not n or not h or r["reply"]!="p" or s["ball"][0]>=0 or not initial_request(rows,i):continue
        kick=None
        for e in ts[bisect_left(times,i):bisect_left(times,i+15)]:
            if rows[e["tick"]]["state"]["mode"]!="normal" or rows[e["tick"]]["state"]["score"]!=s["score"] or e["team"] or e["shirt"]!=n:break
            if e["type"]=="kicked" and e["action"]=="short pass":kick=e;break
        if not kick or not kick.get("targets"):continue
        t=route(s,h,"p")
        if not t:continue
        x,m=features(rows,i,t["shirt"]);y=kick["targets"][-1]
        if y>=0 and m[y]:out.append((x,m,y,t["shirt"]))
    return out
def fork_samples():
    records=[]
    for p in groups()["second"]:
        rs=read(FORKS/"physical/second"/p.name)
        if not rs:continue
        rows=load_match(p)["decisions"]
        for r in rs:
            kick=r["arms"]["read"]["kick"]
            if not kick or r["chosen"]!="p" or kick["target"] is None:continue
            x,m=features(rows,r["tick"],r["receiver"])
            if m[kick["target"]]:records.append((x,m,kick["target"],r["receiver"]))
    return records
def matrix(rows):return tuple(np.array(v) for v in zip(*rows))
def metrics(ps,y,nom):
    order=np.argsort(-ps,axis=1);idx=np.arange(len(y));hi=ps[idx,order[:,0]]>=.65
    return dict(n=len(y),nominal=int((nom==y).sum()),top1=int((order[:,0]==y).sum()),top2=int(np.any(order[:,:2]==y[:,None],axis=1).sum()),
                high=int(hi.sum()),high_correct=int((hi&(order[:,0]==y)).sum()),nll=round(float(-np.log(np.maximum(1e-12,ps[idx,y])).mean()),4))
def main():
    OUT.mkdir(exist_ok=True);paths={"train":training_paths()[:60],"tune":training_paths()[60:],"first":fresh("first"),"second":fresh("second")}
    frozen_json(OUT/"design.json",dict(groups={k:[p.name for p,c in ps] for k,ps in paths.items()},method="Fit a shared receiver ranker on physical ground kicks. Condition on observed headings, passer motion, geometry to each teammate and the forward movement bias of this policy. Learn only from 60 older hard fixtures and select shrinkage on 20 others. Test against the geometric recipient on two disjoint 40-match hard samples and separately on the 15 kicks from pressure-triggered counterfactual passes. For a usable improvement require more correct top-1 recipients than geometry on both 40s. Report uncertainty and the small transfer check."))
    data={}
    with ProcessPoolExecutor(3) as pool:
        for group,ps in paths.items():data[group]=matrix([r for rs in pool.map(samples,ps) for r in rs])
    data["interventions"]=matrix(fork_samples())
    x,m,y,_=data["train"];mu=x[m].mean(axis=0);scale=np.maximum(.07,x[m].std(axis=0));norm=lambda x:np.clip((x-mu)/scale,-5,5)
    def calc(data,w):
        x,m,y,n=data;return metrics(probabilities(norm(x),m,w),y,n)
    best=min(((fit(norm(x),m,y,p),p) for p in (.01,.04,.12)),key=lambda item:calc(data["tune"],item[0])["nll"]);w,p=best
    result={k:calc(d,w) for k,d in data.items()};save(OUT/"model.json",dict(mean=mu.tolist(),scale=scale.tolist(),weights=w.tolist(),penalty=p))
    save(OUT/"report.json",dict(groups=result,passed=all(result[k]["top1"]>result[k]["nominal"] for k in ("first","second"))));print(result,flush=True)
if __name__=="__main__":main()
