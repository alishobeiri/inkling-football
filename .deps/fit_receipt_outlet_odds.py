"""Fit and independently check completion, progression and turnover probabilities for each button."""
import json
import time
import numpy as np

from audit_reactive_outlet_contacts import DEST as CONTACTS
from collect_reactive_outlets import OUT as FORKS
from compare_clean_defenses import frozen_json
from fit_reactive_outlet_policy import ready
from match_store import save
from receipt_outlet_odds import probability
from test_receipt_outlet_matches import STUDY

OUT=STUDY/"likelihoods"


def examples(group):
    records={}
    for p in sorted((FORKS/group).glob("seed-*.json")):
        for r in json.loads(p.read_text())["records"]:
            r["labels"]={m:{k:a[k] for k in ("own_half_loss","outlet","progress")} for m,a in r["arms"].items()}
            records[r["seed"],r["tick"]]=r
    for p in sorted((CONTACTS/group).glob("match-*.json")):
        for a in json.loads(p.read_text()):
            records[a["seed"],a["tick"]]["labels"][a["mode"]]["short"]=a["kick"]==4
    return list(records.values())


def fit(rs,mode,event):
    x=np.array([r["x"] for r in rs]);y=np.array([r["labels"][mode][event] for r in rs],dtype=float)
    mu=x.mean(0);scale=np.maximum(.15,x.std(0))
    z=np.column_stack([np.ones(len(rs)),np.clip((x-mu)/scale,-3,3)])
    rate=(y.sum()+.5)/(len(y)+1)
    beta=np.zeros(z.shape[1]);beta[0]=np.log(rate/(1-rate))
    reg=np.eye(len(beta))*30;reg[0,0]=.05
    for _ in range(20):
        p=1/(1+np.exp(-np.clip(z@beta,-30,30)))
        delta=np.linalg.solve(z.T@((p*(1-p))[:,None]*z)+reg,z.T@(p-y)+reg@beta)
        beta-=delta
        if abs(delta).max()<1e-6:break
    return dict(mean=mu.tolist(),scale=scale.tolist(),weights=beta[1:].tolist(),bias=float(beta[0]),rate=rate)


def losses(rs,mode,event,head):
    return [(float(r["labels"][mode][event]),probability(r["x"],head),head["rate"]) for r in rs]


def metrics(values):
    a=np.array(values);y,p,base=a.T
    return dict(n=len(y),actual=float(y.mean()),predicted=float(p.mean()),brier=float(np.mean((p-y)**2)),
                reference=float(np.mean((base-y)**2)))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Ridge logistic probabilities from independent, reactive fork outcomes. "
        "Score on three whole-match folds in the sixty earlier fixtures, retain a statistic when Brier error improves by "
        "at least 1 percent over the training rate. Show the paired move and pass figures only for endpoints for which "
        "both qualify. Independently verify forecasts and measure the football model's greedy decisions with both menus "
        "on the forty recent fixtures. Give the model rounded deciles; these are estimates, not observed future outcomes."))
    while not ready("earlier") or not (CONTACTS/"earlier.json").exists():time.sleep(2)
    train=examples("earlier");heads={};crossfit={}
    for m in ("usual","pass"):
        events=["own_half_loss","outlet","progress"]+(["short"] if m=="pass" else [])
        for event in events:
            held=[]
            for fold in range(3):
                head=fit([r for r in train if r["seed"]%3!=fold],m,event)
                held.extend(losses([r for r in train if r["seed"]%3==fold],m,event,head))
            k=m+"/"+event
            stats=metrics(held);crossfit[k]=stats
            if stats["brier"]<=.99*stats["reference"]:heads[k]=fit(train,m,event)
    for event in ("own_half_loss","outlet","progress"):
        if not all(m+"/"+event in heads for m in ("usual","pass")):
            for m in ("usual","pass"):heads.pop(m+"/"+event,None)
    frozen_json(OUT/"heads.json",heads)
    while not ready("recent") or not (CONTACTS/"recent.json").exists():time.sleep(2)
    check=examples("recent")
    held={k:metrics(losses(check,*k.split("/"),head)) for k,head in heads.items()}
    save(OUT/"calibration.json",dict(shown=list(heads),crossfit=crossfit,held_out=held))
    print("Shown",list(heads),"check",held,flush=True)
