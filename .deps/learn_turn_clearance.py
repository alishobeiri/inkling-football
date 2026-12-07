"""Learn the six-tick clearance of an initial run button and check it on actual forked turns."""
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot

import numpy as np

from audit_pre_receipt_motion import groups
from compare_clean_defenses import frozen_json
from match_store import load_match,save
from play_crowded_warning import read
from short_pass_projection import projected,UNIT
from shot_preparation import metres
from test_carrier_escape_lane import OUT as STUDY

OUT=STUDY/"learned-clearance"


def features(s,key):
    n=s["active"];p=metres(s["ours"][n]);vx,vy=metres(s["ours_direction"][n]);dx,dy=UNIT[key]
    speed=hypot(vx,vy);desired=max(.4,min(.8,speed))
    rivals=[j for j,on in enumerate(s["theirs_active"]) if on]
    near=min(rivals,key=lambda j:dist(p,metres(s["theirs"][j])))
    ox,oy=metres(s["theirs"][near]);ovx,ovy=metres(s["theirs_direction"][near])
    now=dist(p,(ox,oy));gaps=[];coast=[]
    for t in (2,4,6):
        point=(p[0]+1.5*vx+(t-1.5)*desired*dx,p[1]+1.5*vy+(t-1.5)*desired*dy)
        future=[projected(s,"theirs",j,t) for j in rivals]
        gaps.append(min(dist(point,o) for o in future))
        coast.append(min(dist((p[0]+t*vx,p[1]+t*vy),o) for o in future))
    along=vx*dx+vy*dy;cross=vx*dy-vy*dx
    rx=ox-p[0];ry=oy-p[1];den=max(.1,now)
    facts=[now,*gaps,*coast,speed,along,cross,abs(cross),dx,abs(dy),vx,abs(vy),
           (rx*dx+ry*dy)/den,(rx*vx+ry*vy)/den,(rx*ovx+ry*ovy)/den,
           (ovx*dx+ovy*dy),hypot(ovx,ovy),p[0]/54.4,abs(p[1])/33,
           float("sprint" in s["sticky"]),float("dribble" in s["sticky"]),
           dist(p,metres(s["ball"])),s["ball"][2],along*(gaps[-1]-coast[-1]),
           speed*(gaps[-1]-now),float(key=="6")]
    return facts


def examples(path):
    g=load_match(path);rows=g["decisions"];result=[]
    for i in range(g["seed"]%3,len(rows)-6,3):
        row=rows[i];s=row["state"];key=row["reply"];n=s["active"]
        if (not n or key not in UNIT or s["mode"]!="normal" or s["ball"][0]>=0 or s["possession"]!=[0,n]):continue
        if s["score"][1]:break
        pos=metres(s["ours"][n])
        nearest=min(dist(pos,metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
        if not 1<=nearest<=10:continue
        end=rows[i+6]["state"]
        # Physical marker spacing is observed for the starting shirt even if possession changes.
        if not end["ours_active"][n]:continue
        p6=metres(end["ours"][n]);label=min(dist(p6,metres(p)) for p,on in zip(end["theirs"],end["theirs_active"]) if on)
        result.append((features(s,key),label))
    return result


def fit(x,y,regularization):
    mean=x.mean(axis=0);scale=np.maximum(x.std(axis=0),.15)
    z=np.clip((x-mean)/scale,-5,5);delta=y-x[:,3];bias=delta.mean()
    weights=np.linalg.solve(z.T@z+regularization*np.eye(z.shape[1]),z.T@(delta-bias))
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=weights.tolist(),bias=float(bias))


def estimate(x,h):
    x=np.asarray(x)
    return np.maximum(0,x[...,3]+h["bias"]+np.clip((x-h["mean"])/h["scale"],-5,5)@h["weights"])


def measures(x,y,h):
    pred=estimate(x,h) if h else x[:,3]
    return dict(n=len(y),mae=float(np.abs(pred-y).mean()),bias=float((pred-y).mean()))


def main():
    OUT.mkdir(exist_ok=True)
    gs=groups();cohorts=dict(train=gs["first"]+gs["random"][:20],tune=gs["random"][20:40],held=gs["second"])
    seeds=[{p.name for p in z} for z in [*cohorts.values(),gs["screen"]]]
    assert sum(map(len,seeds))==len(set.union(*seeds))
    frozen_json(OUT/"design.json",dict(groups={k:[p.name for p in z] for k,z in cohorts.items()},paired="screen",
        method="Fit a regularized residual for physical marker clearance six ticks after a native first run command on 60 complete hard games. Tune mean absolute error on 20 others and hold out 40 different games. Evaluate the paired clearance difference independently on the 41 verified turn vs carry branches. Select a candidate only for at least 0.5 m predicted extra space. To justify another prospective trial require better held and paired-difference error, five selected changes, fewer five-second own-half losses, and no worse 30-second GA or goal difference."))
    data={}
    with ProcessPoolExecutor(3) as pool:
        for g,paths in cohorts.items():
            rows=[r for z in pool.map(examples,paths) for r in z];x,y=zip(*rows)
            data[g]=np.asarray(x),np.asarray(y)
    candidates=[fit(*data["train"],l2) for l2 in (3,30,150)]
    head=min(candidates,key=lambda h:measures(*data["tune"],h)["mae"])
    frozen_json(OUT/"model.json",head)
    results={g:{name:measures(x,y,h) for name,h in (("rigid",None),("learned",head))} for g,(x,y) in data.items()}
    physical={(r["seed"],r["tick"]):r for r in read(STUDY/"screen-physical.json")["decisions"]}
    pairs=[]
    for path in gs["screen"]:
        rs=read(STUDY/"screen"/path.name.replace("match-","seed-"))["records"]
        rs=[r for r in rs if r["chosen"]!=r["tag"]["original"]]
        if not rs:continue
        rows=load_match(path)["decisions"]
        for r in rs:
            tick=r["tick"];s=rows[tick]["state"];measurement=physical[r["seed"],tick]
            x=np.array([features(s,r["tag"]["original"]),features(s,r["chosen"])])
            learned=float(np.diff(estimate(x,head))[0])
            actual=measurement["read"]["gap"]-measurement["current"]["gap"]
            pairs.append(dict(seed=r["seed"],tick=tick,actual=actual,rigid=float(x[1,3]-x[0,3]),learned=learned,
                selected=bool(learned>=.5),arms={a:{k:r["arms"][a][k] for k in ("gf","ga","own_half_loss")} for a in ("current","read")}))
    assert len(pairs)==len(physical)
    paired={name:float(np.mean([abs(r[name]-r["actual"]) for r in pairs])) for name in ("rigid","learned")}
    selected=[r for r in pairs if r["selected"]]
    totals={a:{k:sum(r["arms"][a][k] for r in selected) for k in ("gf","ga","own_half_loss")} for a in ("current","read")}
    a,b=totals.values()
    passed=(results["held"]["learned"]["mae"]<results["held"]["rigid"]["mae"] and paired["learned"]<paired["rigid"]
            and len(selected)>=5 and b["own_half_loss"]<a["own_half_loss"] and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>=a["gf"]-a["ga"])
    report=dict(groups=results,paired_difference_error=paired,selected=len(selected),outcomes=totals,passed=passed)
    save(OUT/"paired.json",pairs);save(OUT/"report.json",report);print(report,flush=True)


if __name__=="__main__":
    main()
