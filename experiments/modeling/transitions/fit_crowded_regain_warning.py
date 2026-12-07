"""Learn an early crowded-touch warning from unselected hard fixtures, split by match."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json
import numpy as np

from compare_clean_defenses import frozen_json
from crowded_regain import read, vector
from fit_first_touch_danger import fit
from match_store import load_match, save
from play_first_touch_context import OUT as PRIOR
from qualify_inkling import file_hash
from shot_preparation import metres
from test_contact_refresh import OUT as PREVIOUS, LEDGER

OUT=LEDGER/"crowded-regain-warning"
HEADS=("contact","brief","early")


def fixtures():
    sha=json.loads((PREVIOUS/"design.json").read_text())["players"]["current"];paths={}
    for root in (PRIOR,PREVIOUS,PREVIOUS/"carrier-only-matches"):
        for ver in root.glob("*/*/verified-decisions.json"):
            folder=ver.parent
            if file_hash(folder/"features.json")!=sha:continue
            assert json.loads((folder/"settings.json").read_text())["scenario"]=="11_vs_11_hard_stochastic"
            for row in json.loads(ver.read_text()):
                if row["verified_decisions"]==3001:paths.setdefault(row["seed"],folder/f"match-{row['seed']}.json")
    seeds=sorted(n for n in paths if 19145<=n<19385)
    assert len(seeds)==240
    return {g:[paths[s] for s in ss] for g,ss in (("train",seeds[:120]),("tune",seeds[120:160]),("held",seeds[160:]))}


def actual(rows,i):
    s=rows[i]["state"];n=s["active"]
    for j in range(i+1,i+6):
        z=rows[j]["state"]
        if z["score"]!=s["score"] or z["mode"]!="normal":break
        if z["possession"][0]!=0:continue
        if z["possession"][1]!=n or z["active"]!=n:return None
        pos=metres(z["ours"][n])
        if min(dist(pos,metres(p)) for p,on in zip(z["theirs"],z["theirs_active"]) if on)>2.5:return None
        last=j
        while last<j+5 and rows[last+1]["state"]["possession"]==[0,n]:last+=1
        brief=False
        if last-j<5:
            for k in range(last+1,last+11):
                u=rows[k]["state"]
                if u["mode"]!="normal" or u["score"]!=s["score"]:break
                if u["possession"][0]!=-1:
                    brief=u["possession"][0]==1
                    break
        return j-i,int(brief),j
    return None


def examples(path):
    g=load_match(path);rows=g["decisions"];result=[]
    for i,row in enumerate(rows[:-23]):
        f=read(row["state"])
        if f is None:continue
        y=actual(rows,i)
        result.append((i,vector(f),[int(y is not None),int(y is not None and y[1]),
                                      int(y is not None and y[0]>=2)],None if y is None else y[2]))
    return g["seed"],result


def estimates(x,head):
    z=np.clip((x-head["mean"])/head["scale"],-3,3)
    return 1/(1+np.exp(-np.clip(z@head["weights"]+head["bias"],-30,30)))


def assess(games,heads,thresholds):
    counts=Counter();labels=[];preds=[];observed=set();warned=set();lead=[]
    for seed,rows in games:
        if not rows:continue
        x=np.array([r[1] for r in rows]);ps=np.column_stack([estimates(x,heads[k]) for k in HEADS])
        last=-20
        for (tick,_,y,target),p in zip(rows,ps):
            labels.append(y);preds.append(p)
            if target is not None and y[2]:observed.add((seed,target))
            if p[2]<thresholds["early"] or p[1]<thresholds["brief"] or tick-last<12:continue
            counts["warnings"]+=1;counts["actual_contact"]+=y[0];counts["actual_brief"]+=y[1]
            if y[2]:
                warned.add((seed,target));lead.append(target-tick)
            last=tick
    a=np.array(labels);p=np.array(preds)
    return dict(windows=len(a),rates=dict(zip(HEADS,a.mean(0).tolist())),brier=dict(zip(HEADS,((p-a)**2).mean(0).tolist())),
                constant_brier=dict(zip(HEADS,((a-np.array([heads[k]["rate"] for k in HEADS]))**2).mean(0).tolist())),
                counts=counts,eligible_early_events=len(observed),warned_early_events=len(warned),
                median_early_lead_ticks=float(np.median(lead)) if lead else None)


def main():
    OUT.mkdir(exist_ok=True)
    paths=fixtures()
    frozen_json(OUT/"design.json",dict(groups={g:[int(p.stem[6:]) for p in ps] for g,ps in paths.items()},
        method="Observe all plausible low-ball defensive approaches before the first opponent goal, without selecting for eventual outcome. Predict the controlled shirt acquiring the ball within five ticks with a rival within 2.5 m, a brief regain lost within five controlled ticks, and contact two to five ticks ahead. Train on 120 matches, choose warning thresholds on 40, evaluate once on 80. A 12-tick refractory period avoids repeatedly counting the same approach."))
    with ProcessPoolExecutor(4) as pool:
        groups={g:list(pool.map(examples,ps)) for g,ps in paths.items()}
    train=[r for _,rs in groups["train"] for r in rs]
    heads={}
    for j,k in enumerate(HEADS):
        rows=[(r[1],r[2][j]) for r in train];head=fit(rows);head["rate"]=sum(v for _,v in rows)/len(rows);heads[k]=head
    # Pick enough early warning to act while concentrating on likely brief turnovers.
    candidates=[]
    for early in (.18,.25,.32,.4,.5,.6):
        for brief in (.06,.10,.14):
            cut=dict(early=early,brief=brief);r=assess(groups["tune"],heads,cut);n=r["counts"]["warnings"]
            if n<40:continue
            true=r["warned_early_events"];precision=true/n;recall=true/max(1,r["eligible_early_events"])
            candidates.append((2*precision*recall/max(1e-9,precision+recall),cut))
    if not candidates:raise RuntimeError("Insufficient training evidence for any warning level")
    cut=max(candidates,key=lambda p:p[0])[1]
    frozen_json(OUT/"warning.json",dict(heads=heads,thresholds=cut))
    reports={g:assess(rs,heads,cut) for g,rs in groups.items()}
    for g,r in reports.items():print(g,json.dumps(r),flush=True)
    save(OUT/"warning-validation.json",dict(thresholds=cut,groups=reports))


if __name__=="__main__":main()
