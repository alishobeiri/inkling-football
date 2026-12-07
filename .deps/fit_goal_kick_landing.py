"""Fit and validate first contested touches of the opponent's goal kicks, split by match."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np

from audit_running_balls import fixtures
from branch_box_approach import OUT as BOX,ROOT,groups
from goal_kick_landing import deflected,flight,opposing
from match_store import load_match,save
from tactical_context import xy

OUT=BOX.parent/"opponent-goal-kicks"


def inspect(path):
    game=load_match(path)
    rows=game["decisions"]
    plays=[]
    for i in range(1,len(rows)-140):
        before,s=rows[i-1]["state"],rows[i]["state"]
        if not opposing(before) or s["mode"]!="normal":
            continue
        contact=None
        for j in range(i,i+60):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"]:
                break
            if z["possession"][0]!=-1:
                contact=j
                break
            # A headed ball may change course or speed without becoming owned.
            if j>=i+2:
                prev=rows[j-1]["state"]
                if deflected(prev,z):
                    contact=j-1
                    break
        s_end=rows[i+140]["state"]
        first=None
        for r in rows[i:i+60]:
            z=r["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"]:
                break
            if z["possession"][0]>=0:
                first=z["possession"][0]
                break
        samples=[]
        if contact is not None and contact>i+3:
            cx,cy=xy(rows[contact]["state"]["ball"])
            for j in range(i,contact,2):
                z=rows[j]["state"]
                if z["ball"][2]<1 or z["ball_direction"][0]>=0:
                    continue
                x,y=xy(z["ball"])
                # Reflect around the pitch axis so the initial kick travels toward positive y.
                sign=1 if s["ball_direction"][1]>=0 else -1
                row=flight(z,j-i)
                for k in (5,9,11):
                    row[k]*=sign
                samples.append(dict(age=j-i,x=row,y=[(cx-x)*54.4,(cy-y)*54.4*sign,contact-j]))
        plays.append(dict(seed=game["seed"],tick=i,first=first,flight_ticks=None if contact is None else contact-i,
                          ga=s_end["score"][1]-s["score"][1],gf=s_end["score"][0]-s["score"][0],samples=samples))
    return plays


def arrays(plays):
    samples=[s for p in plays for s in p["samples"]]
    return np.array([s["x"] for s in samples]),np.array([s["y"] for s in samples]),np.array([s["age"] for s in samples])


def main():
    OUT.mkdir(exist_ok=True)
    archive=sorted(fixtures(),key=lambda p:int(p.stem.split("-")[-1]))
    testing=archive[::4]
    training=[p for p in archive if p not in testing]
    assert len(training)==120 and len(testing)==40 and len({p.name for p in archive+groups()["test"]})==220
    save(OUT/"design.json",dict(training=[p.name for p in training],calibration=[p.name for p in testing],
         method="Detect the first observed possession or abrupt low ball deflection near a player after their goal kick. "
         "Predict metres to that point and ticks until contact using only the flight so far. Fit on 120 medium "
         "fixtures and evaluate once on 40 other matches. Use in play only if median endpoint error is below "
         "three metres and 75th percentile time error below five ticks when the ball has flown at least 0.4 s."))
    sets={}
    for key,paths in (("training",training),("calibration",testing)):
        with ProcessPoolExecutor(max_workers=4) as pool:
            plays=[p for batch in pool.map(inspect,paths) for p in batch]
        sets[key]=plays
        save(OUT/(key+"-openings.json"),[{k:v for k,v in p.items() if k!="samples"} for p in plays])
    x,y,_=arrays(sets["training"])
    mean=x.mean(0)
    scale=x.std(0).clip(.04)
    mean[0]=0
    scale[0]=1
    inputs=(x-mean)/scale
    w=np.linalg.solve(inputs.T@inputs+np.eye(len(mean))*2,inputs.T@y)
    xx,yy,age=arrays(sets["calibration"])
    error=(xx-mean)/scale@w-yy
    metrics={}
    for name,sel in (("all",age>=0),("after_four_ticks",age>=4),("early",(age>=4)&(age<=10))):
        metres=np.linalg.norm(error[sel,:2],axis=1)
        time=abs(error[sel,2])
        metrics[name]=dict(samples=int(sel.sum()),median_metres=float(np.median(metres)),
                           p75_metres=float(np.quantile(metres,.75)),p75_ticks=float(np.quantile(time,.75)))
    a=metrics["after_four_ticks"]
    model=dict(mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist())
    save(OUT/"landing.json",model)
    counts={k:dict(kicks=len(v),first_ours=sum(p["first"]==0 for p in v),first_theirs=sum(p["first"]==1 for p in v),
                   goals_for=sum(p["gf"] for p in v),goals_against=sum(p["ga"] for p in v),
                   observed_contacts=sum(p["flight_ticks"] is not None for p in v)) for k,v in sets.items()}
    cfg=dict(path=str((OUT/"landing.json").relative_to(ROOT)),sha256=sha256((OUT/"landing.json").read_bytes()).hexdigest())
    save(OUT/"calibration.json",dict(usable=a["median_metres"]<3 and a["p75_ticks"]<5,counts=counts,metrics=metrics,config=cfg))
    print(counts,metrics,flush=True)


if __name__=="__main__":
    main()
