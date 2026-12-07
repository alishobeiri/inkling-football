"""Estimate the danger of an opposition counter after Inkling loses the ball in the attacking half."""
from concurrent.futures import ProcessPoolExecutor
from math import dist

import numpy as np

from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import OUT as CONFIRM,SOURCE
from fit_clean_win_value import fit,probability
from fit_crowded_regain_warning import OUT as STUDY,fixtures
from match_store import load_match,save
from shot_preparation import metres
from test_spaced_random_seeds import OUT as RANDOM

OUT=STUDY/"attacking-half-counter"


def formation(s):
    ball=metres(s["ball"]);n=s["possession"][1]
    ours={j:metres(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j and on}
    theirs={j:metres(p) for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if j and on}
    if not ours or not theirs:return
    ahead=[(j,q) for j,q in theirs.items() if j!=n and q[0]<ball[0] and abs(q[1])<23]
    backs=[q for q in ours.values() if q[0]<ball[0]]
    depth=sorted(q[0] for q in ours.values());runner=[]
    for j,q in ahead:
        marker=min((dist(p,q) for p in ours.values() if p[0]<q[0]+1),default=30.)
        runner.append((min(18.,marker),max(0.,ball[0]-q[0]),j))
    worst=max(runner,default=(0.,0.,-1),key=lambda z:z[0]+.12*z[1])
    closest=sorted(dist(q,ball) for q in ours.values())
    return [ball[0],abs(ball[1]),len(backs),len(ahead),len(backs)-len(ahead),
            depth[0],depth[1],depth[2],depth[2]-depth[0],min(25,closest[0]),min(30,closest[1]),
            sum(abs(q[1])<13 for q in backs),sum(d>5 for d,_,j in runner),worst[0],
            min(45,worst[1]),metres(s["ball_direction"])[0]]


def events(path):
    g=load_match(path);rs=g["decisions"]+[dict(state=g["final_state"])];last=None;items=[]
    for i,row in enumerate(rs[:-1]):
        s=row["state"]
        if s["score"][1]:break
        if s["mode"]!="normal":last=None;continue
        side,n=s["possession"]
        if side<0:continue
        if last and last[0]==0 and side==1 and i-last[1]<=40 and rs[last[1]]["state"]["ball"][0]>0 and s["score"]==rs[last[1]]["state"]["score"]:
            x=formation(s)
            if x is not None:
                entry=goal=False
                for j in range(i,min(i+151,len(rs))):
                    z=rs[j]["state"]
                    if z["score"][1]>s["score"][1]:goal=True;break
                    if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"][0]==0:break
                    if z["possession"][0]==1 and z["ball"][0]<-.68 and abs(metres(z["ball"])[1])<20:entry=True
                items.append(dict(seed=g["seed"],tick=i,x=x,danger=entry or goal,goal=goal))
        last=side,i
    return items


def metrics(rs,h,cut):
    p=probability(np.array([r["x"] for r in rs]),h);y=np.array([r["danger"] for r in rs])
    warned=p>=cut;goals=np.array([r["goal"] for r in rs])
    return dict(losses=len(rs),box_or_goal=int(y.sum()),goals=int(goals.sum()),flagged=int(warned.sum()),
                flagged_danger=int((y&warned).sum()),flagged_goals=int((goals&warned).sum()),brier=float(((y-p)**2).mean()))


def main():
    OUT.mkdir(exist_ok=True);archive=fixtures()
    groups={"train":archive["train"]+archive["tune"],"tune":sorted(SOURCE.glob("screen-*/warning/match-*.json")),
            "paired":sorted(CONFIRM.glob("*-*/warning/match-*.json")),"random":sorted(RANDOM.glob("independent/selected/match-*.json"))}
    assert [len(ps) for ps in groups.values()]==[160,40,80,20]
    frozen_json(OUT/"design.json",dict(seeds={k:[p.name for p in ps] for k,ps in groups.items()},
        method="At an opposition recovery after our last controlled touch in the attacking half, use current carrier location, distance to our outfielders, the defensive line, and opponents ahead of the ball without a goal-side marker. Predict an uninterrupted central box entry or goal within fifteen seconds. Only consider losses before the first concession. Fit on 160 older hard games, tune shrinkage and the high-risk quartile on 40 discovery games, test on the 80 prospective and 20 random games separately. Compare Brier score with a location-only model and require higher danger rates in warnings than elsewhere on both."))
    with ProcessPoolExecutor(3) as pool:rs={g:[r for chunk in pool.map(events,ps) for r in chunk] for g,ps in groups.items()}
    train=rs["train"];x=np.array([r["x"] for r in train]);y=np.array([float(r["danger"]) for r in train])
    base=fit(x,y,2,15);opts=[fit(x,y,x.shape[1],p) for p in (15,60,180)]
    h=min(opts,key=lambda m:metrics(rs["tune"],m,1.)["brier"])
    cut=float(np.quantile(probability(np.array([r["x"] for r in rs["tune"]]),h),.75))
    frozen_json(OUT/"model.json",dict(head=h,cut=cut))
    reports={g:{k:metrics(items,m,cut) for k,m in (("field_only",base),("formation",h))} for g,items in rs.items()}
    def better(e):
        f=e["formation"];n=f["flagged"]
        return f["brier"]<e["field_only"]["brier"] and 0<n<f["losses"] and f["flagged_danger"]/n>(f["box_or_goal"]-f["flagged_danger"])/(f["losses"]-n)
    report=dict(groups=reports,qualified=all(better(reports[g]) for g in ("paired","random")))
    save(OUT/"report.json",report);print(report,flush=True)


if __name__=="__main__":main()
