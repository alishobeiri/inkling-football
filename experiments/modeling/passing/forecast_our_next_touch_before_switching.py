"""Estimate whether the usual player will recover a loose ball before the opponent does."""
from concurrent.futures import ProcessPoolExecutor
from math import dist, hypot, log
from pathlib import Path

from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature
from learn_interceptions_during_opponent_passes import fit
from match_store import save
from play_defensive_context_through_full_time import study
from receiver_interception_risk import estimate
from running_ball import ball_at
from short_pass_projection import projected
from shot_preparation import M, metres
from trace_the_sprint_players_matches import OUT as TRACES, load, trace_path


OUT=TRACES.parent/"loose-ball-switch-timing/next-control"
WINDOW=20


def values(s, previous_side, loose_ticks):
    ball=metres(s["ball"])
    dx,dy=metres(s["ball_direction"])
    x=[ball[0],abs(ball[1]),dx,abs(dy),hypot(dx,dy),s["ball"][2],s["ball_direction"][2],
       min(20,loose_ticks),int(previous_side==0),int(previous_side==1)]
    for ticks in (0,4,8,12):
        point=tuple(v*M for v in ball_at(s,ticks))
        gaps={}
        for team in ("ours","theirs"):
            gaps[team]=sorted(dist(point,projected(s,team,j,min(ticks,4)))
                              for j,on in enumerate(s[team+"_active"]) if on)
        x.extend([gaps["ours"][0],gaps["theirs"][0],gaps["ours"][0]-gaps["theirs"][0],
                  gaps["ours"][1]-gaps["theirs"][1],dist(point,projected(s,"ours",s["active"],min(ticks,4)))])
    return x


def next_touch(states,t):
    for age,s in enumerate(states[t+1:t+WINDOW+1],1):
        if s["mode"]!="normal" or s["score"]!=states[t]["score"]:
            return "stoppage",age
        side,_=s["possession"]
        if side>=0:
            return ("ours" if side==0 else "theirs"),age
    return "uncontrolled",WINDOW


def collect(job):
    group,p,switch=job
    seed=int(p.stem[6:])
    source=trace_path(group,p)
    stamp=signature(source)
    dest=OUT/group/p.name
    if dest.is_file():
        r=read(dest)
        check(r["trace"]==stamp and r["switch_tick"]==switch,"Next-touch sample changed")
        return r
    states=load(source)["states"]
    ordinary=[]
    special=None
    previous=None
    seen=False
    age=0
    censored=0
    for t,s in enumerate(states):
        if s["score"][1]:
            break
        if s["mode"]!="normal" or t and s["score"]!=states[t-1]["score"]:
            previous=None
            age=0
            seen=False
            continue
        side,_=s["possession"]
        if side>=0:
            previous=side
            age=0
            seen=False
            continue
        age+=1
        if s["ball"][0]>0 or metres(s["ball_direction"])[0]>-.15 or seen and t!=switch:
            continue
        first=not seen
        seen=True
        if t+WINDOW>=len(states):
            censored+=first
            continue
        outcome,delay=next_touch(states,t)
        e=dict(seed=seed,tick=t,correct=outcome=="ours",outcome=outcome,delay=delay,x=values(s,previous,age))
        if first:
            ordinary.append(e)
        if t==switch:
            special=e
    check(switch is None or special is not None or switch+WINDOW>=len(states),"Original switch absent from sample")
    r=dict(seed=seed,trace=stamp,switch_tick=switch,ordinary=ordinary,special=special,censored=censored)
    save(dest,r)
    return r


def grade(rows,models):
    preds=[]
    for row in rows:
        m,prior=models[row["seed"]]
        preds.append((row["correct"],estimate(row["x"],m),prior))
    def errors(i):
        return dict(brier=sum((r[0]-r[i])**2 for r in preds)/len(preds),
                    log_loss=-sum(log(max(1e-12,r[i] if r[0] else 1-r[i])) for r in preds)/len(preds))
    groups={}
    for name,lo,hi in (("below 25%",0,.25),("25 to 75%",.25,.75),("75% or higher",.75,1.01)):
        band=[r for r in preds if lo<=r[1]<hi]
        groups[name]=dict(balls=len(band),ours=sum(r[0] for r in band),expected=sum(r[1] for r in band))
    return dict(balls=len(rows),ours=sum(r[0] for r in preds),model=errors(1),constant=errors(2),bands=groups)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),estimator=signature(Path(fit.__code__.co_filename)),
        method="Take the first eligible loose-ball observation on each open-play flight into our half before "
        "the first concession. Count our first control within two seconds, before an opponent or a stoppage. "
        "Use observations of both teams, ball travel, height, the last team in control, and the current shirt. "
        "Score complete public matches with every flight from that fixture excluded from fitting, then freeze "
        "for sixty separate games. Also score the actual first switch opportunity in every changed fixture "
        "without training on its match. To show the probability to Inkling, require Brier and log loss below "
        "the constant on both fixture sets and both slices. This probability describes the existing sprint "
        "player's next control. Actual paired alternatives are needed to judge whether switching helps."))
    paths=read(TRACES/"design.json")["fixtures"]
    train=[]
    results={}
    for group,suffix in (("public",""),("archived","-archive")):
        (OUT/group).mkdir(exist_ok=True)
        first=read(study("switch-for-loose-ball"+suffix)/"first-switch-outcomes.json")["records"]
        switches={e["seed"]:e["tick"] for e in first}
        with ProcessPoolExecutor(3) as pool:
            records=list(pool.map(collect,[(group,Path(p),switches.get(int(Path(p).stem[6:]))) for p in paths[group]]))
        rows=[e for r in records for e in r["ordinary"]]
        specific=[r["special"] for r in records if r["special"] is not None]
        seeds={r["seed"] for r in records}
        if group=="public":
            train=rows
            models={}
            for seed in seeds:
                other=[e for e in rows if e["seed"]!=seed]
                models[seed]=(fit(other),sum(e["correct"] for e in other)/len(other))
            frozen=fit(train)
            prior=sum(e["correct"] for e in train)/len(train)
            frozen_json(OUT/"model.json",dict(model=frozen,prior=prior))
        else:
            check(seeds.isdisjoint(e["seed"] for e in train),"Training and evaluation fixtures overlap")
            models={seed:(frozen,prior) for seed in seeds}
        results[group]={k:grade(r,models) for k,r in (("all",rows),("first changed switch",specific))}
        probs=[dict(seed=e["seed"],tick=e["tick"],ours=estimate(e["x"],models[e["seed"]][0])) for e in specific]
        save(OUT/(group+"-switch-forecasts.json"),probs)
        print(group,[(k,v["balls"],v["model"]["brier"],v["constant"]["brier"]) for k,v in results[group].items()],flush=True)
    passed=all(r["model"][metric]<r["constant"][metric] for g in results.values()
               for r in g.values() for metric in ("brier","log_loss"))
    save(OUT/"results.json",dict(passed=passed,groups=results))


if __name__=="__main__":
    main()
