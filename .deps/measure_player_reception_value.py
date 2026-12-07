"""Estimate the following 30 seconds of goal difference at a teammate's first control."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json
import numpy as np

from compare_clean_defenses import frozen_json
from compare_pass_roles_in_matches import OUT
from fit_shooting_lane import archive
from match_store import load_match,save
from player_context import ROLES
from replay_outlet_afterstates import files
from shot_preparation import metres


def extract(path):
    g=load_match(path);ss=[r["state"] for r in g["decisions"]]+[g["final_state"]]
    prev=None;last=-100;rows=[]
    for i,s in enumerate(ss[:-300]):
        if s["mode"]!="normal":
            prev=None;continue
        team,n=s["possession"]
        if team==-1:continue
        opening=prev is not None and prev[0]==0 and team==0 and n!=prev[1] and i-last<=40
        prev=(team,n);last=i
        if not opening:continue
        p=metres(s["ours"][n]);b=metres(s["ball"])
        opponents=[metres(pt) for pt,on in zip(s["theirs"],s["theirs_active"]) if on]
        role=s["ours_roles"][n]
        next_score=ss[i+300]["score"]
        rows.append((g["seed"],i,role,n,p[0],p[1],min(dist(p,q) for q in opponents),
                     s["score"][0]-s["score"][1],s["steps_left"],int(next_score[0]-s["score"][0]),
                     int(next_score[1]-s["score"][1])))
    return rows


def vectors(rows,roles):
    result=[]
    for seed,t,role,n,x,y,space,margin,left,gf,ga in rows:
        a=x/54.4;w=abs(y)/34;pressure=min(10,space)/10
        z=[1,a,w,a*a,a*w,w*w,max(0,a-.45),max(0,-a-.45),pressure,a*pressure,
           min(3,max(-3,margin))/3,left/3000]
        if roles:
            for j in range(len(ROLES)):
                on=float(j==role)
                z.extend([on,on*a,on*w])
        result.append(z)
    return np.asarray(result)


def main():
    frozen_json(OUT/"reception-design.json",dict(method="Measure the next 300 ticks, including restarts, from the first normal-play control by a different teammate within 40 ticks of the previous observed teammate possession. Each location, role and pressure is recorded at receipt. Compare a location-and-pressure regression with the same regression plus receiver role and its interactions with depth and width. Train on alternating seeds of the separate archive, evaluate on the existing 40 current-policy matches, and resample whole matches for uncertainty. Cell summaries are observational outcomes."))
    train_paths=archive()[::2];test_paths=files("fresh")
    assert not {p.stem for p in test_paths}&{p.stem for p in train_paths}
    datasets=[]
    for ps in (train_paths,test_paths):
        with ProcessPoolExecutor(max_workers=3) as pool:
            datasets.append([row for sub in pool.map(extract,ps) for row in sub])
    train,test=datasets
    targets=lambda rows:np.array([r[-2]-r[-1] for r in rows])
    yt=targets(train);test_y=targets(test);preds=[]
    for use_roles in (False,True):
        x=vectors(train,use_roles);ridge=20*np.eye(x.shape[1]);ridge[0,0]=0
        w=np.linalg.solve(x.T@x+ridge,x.T@yt)
        preds.append(vectors(test,use_roles)@w)
    base,roles=preds;groups=defaultdict(list);cells=defaultdict(list)
    for r,error in zip(test,(roles-test_y)**2-(base-test_y)**2):
        groups[r[0]].append(error)
        x,y=r[4:6]
        band="defence" if x < -18.1 else "attack" if x > 18.1 else "middle"
        lane="central" if abs(y)<11 else "channel" if abs(y)<22 else "wide"
        cells[(ROLES[r[2]],band,lane)].append(r)
    cluster=np.array([[sum(v),len(v)] for v in groups.values()])
    draws=cluster[np.random.default_rng(754).integers(0,len(cluster),(5000,len(cluster)))].sum(axis=1)
    stats=[]
    for (role,z,lane),vals in sorted(cells.items()):
        stats.append(dict(role=role,zone=z,lane=lane,receipts=len(vals),matches=len({v[0] for v in vals}),
                          goals_for=sum(v[-2] for v in vals),against=sum(v[-1] for v in vals),
                          net_per_100=100*sum(v[-2]-v[-1] for v in vals)/len(vals)))
    report=dict(train_matches=len(train_paths),train_receipts=len(train),test_matches=len(test_paths),test_receipts=len(test),
                location_mse=float(np.mean((base-test_y)**2)),role_location_mse=float(np.mean((roles-test_y)**2)),
                role_minus_location_mse_interval=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist(),cells=stats)
    save(OUT/"reception-values.json",report)
    print("reception", {k:v for k,v in report.items() if k!="cells"},flush=True)


if __name__=="__main__":main()
