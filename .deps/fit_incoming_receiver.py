"""Calibrate early opponent receiver forecasts on every plausible release, including unsuccessful passes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import median
import json

from audit_central_receivers import OUT as PARENT, STUDY, fixtures
from compare_clean_defenses import frozen_json
from crowded_regain import probability
from fit_first_touch_danger import fit
from incoming_central_pass import candidates,cover
from match_store import load_match,save
from shot_preparation import metres

OUT=PARENT/"flight-forecast"


def sources():
    src={p.name:p for ps in fixtures().values() for p in ps}
    for root in (STUDY/"full-matches",STUDY/"opening-tactics/prospective"):
        for d in root.glob("screen-*/current/verified-decisions.json"):
            for r in json.loads(d.read_text()):
                assert r["verified_decisions"]==3001
                p=d.parent/f"match-{r['seed']}.json";src[p.name]=p
    paths=sorted(src.values(),key=lambda p:int(p.stem[6:]))
    assert len(paths)==320
    return dict(train=paths[:160],tune=paths[160:240],held=paths[240:])


def extract(path):
    g=load_match(path);rows=g["decisions"];events=[]
    for i in range(1,len(rows)-17):
        s=rows[i]["state"]
        if s["score"][1]:break
        opts=candidates(rows[i-1]["state"],s)
        if not opts:continue
        actual=None;dt=None;central=False;open_lane=False
        for j in range(i+1,i+17):
            z=rows[j]["state"];side,n=z["possession"]
            if z["score"]!=s["score"] or z["mode"]!="normal":break
            if side==-1:continue
            if side==1 and n!=rows[i-1]["state"]["possession"][1]:
                actual=n;dt=j-i
                central=z["ball"][0]<-.38 and abs(metres(z["ball"])[1])<=16
                open_lane=central and not cover(z,n)["screen"]
            break
        events.append(dict(seed=g["seed"],tick=i,actual=actual,dt=dt,central=central,open=open_lane,
            options=[dict(c,screen=cover(s,c["shirt"])["screen"]) for c in opts]))
    return events


def evaluate(events,model,cut):
    c=Counter();leads=[]
    for e in events:
        opts=e["options"];guess=max(opts,key=lambda o:probability(o["x"],model))
        confidence=probability(guess["x"],model)
        truth=e["actual"];correct=guess["shirt"]==truth
        nearest=min(opts,key=lambda o:o["now"]);linear=min(opts,key=lambda o:o["gap"])
        c.update(eligible_releases=1,true_receptions=truth is not None,any_target_correct=correct,
            nearest_correct=nearest["shirt"]==truth,linear_correct=linear["shirt"]==truth,
            true_central=e["central"],true_open=e["open"])
        if confidence<cut or guess["meet"][0]>-20.672 or abs(guess["meet"][1])>16 or guess["screen"]:continue
        c.update(warnings=1,correct_receiver=correct,correct_central=correct and e["central"],correct_open=correct and e["open"])
        if correct:leads.append(e["dt"])
    c=dict(c);c["median_ticks_to_contact"]=median(leads) if leads else None
    return c


def main():
    OUT.mkdir(exist_ok=True);paths=sources()
    frozen_json(OUT/"design.json",dict(groups={k:[p.name for p in ps] for k,ps in paths.items()},
        method="At the first loose frame after a normal-play opponent touch, rank potential receivers by current motion and ball flight. Include releases that are intercepted, drift loose, or return to the passer. Train on 160 hard matches, select the confidence cutoff for predicting an open central reception on the next 80, and inspect the final 80 once."))
    with ProcessPoolExecutor(4) as pool:
        groups={k:[e for rs in pool.map(extract,ps) for e in rs] for k,ps in paths.items()}
    model=fit([(o["x"],int(o["shirt"]==e["actual"])) for e in groups["train"] for o in e["options"]])
    thresholds=[]
    for cut in (.15,.25,.35,.45,.55,.65,.75):
        v=evaluate(groups["tune"],model,cut)
        if v["warnings"]<35:continue
        f1=2*v["correct_open"]/max(1,v["true_open"]+v["warnings"])
        thresholds.append((f1,cut))
    cut=max(thresholds)[1] if thresholds else .5
    frozen_json(OUT/"model.json",dict(weights=model,cut=cut))
    results={k:evaluate(es,model,cut) for k,es in groups.items()}
    save(OUT/"report.json",dict(cut=cut,groups=results))
    print(json.dumps(results["held"]),flush=True)


if __name__=="__main__":main()
