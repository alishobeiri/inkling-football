"""Fit the probability that an apparent recovery becomes a controlled possession."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from compare_dribble_pursuit import ROOT
from compare_leading_offsides import OUT as PARENT
from fit_offside_attempt import fit
from match_store import load_match,save
from offside_attempt import log_odds
from probe_regain_balance import OUT
from regain_balance import recovery
from recovery_likelihood import measurements

DEST=OUT/"forecasts"
def key(s):return sha256(f"observable recovery v1 medium {s}".encode()).hexdigest()
def paths():
    seen={}
    for p in sorted((ROOT/"runs/hard-development").glob("**/medium/usual/match-*.json")):
        seed=int(p.stem[6:])
        if 14700<=seed<16760:seen.setdefault(seed,p)
    all_paths=[seen[s] for s in sorted(seen,key=key)[:360]]
    groups={"train":all_paths[:240],"tune":all_paths[240:300],"older_test":all_paths[300:]}
    for k in ("development","confirmation"):
        groups[k]=sorted((PARENT/k/"medium/score").glob("match-*.json"))
    assert len({p.name for ps in groups.values() for p in ps})==sum(map(len,groups.values()))
    return groups
def one(p):
    g=load_match(p);rs=g["decisions"]+[dict(state=g["final_state"])]
    rows=[]
    for i in range(len(rs)-22):
        f=recovery(rs,i)
        if f is None:continue
        initial=rs[i]["state"];controlled=0;secure=False
        for j in range(i+1,i+21):
            s=rs[j]["state"];side,n=s["possession"]
            if s["score"]!=initial["score"]:
                secure=s["score"][0]>initial["score"][0];break
            if s["mode"]!="normal" or side==1:break
            if side==0:
                controlled+=1
                if n!=initial["active"] or controlled>=5:
                    secure=True;break
        rows.append(dict(seed=g["seed"],tick=i,x=measurements(initial,f),secure=secure))
    return rows
def assess(rs,model,base):
    probs=np.array([1/(1+np.exp(-log_odds(r["x"],model))) for r in rs])
    y=np.array([r["secure"] for r in rs],float)
    return dict(n=len(y),secured=int(y.sum()),baseline_rate=float(y.mean()),brier=float(np.mean((probs-y)**2)),constant_brier=float(np.mean((base-y)**2)),
        low=dict(n=int((probs<.35).sum()),rate=float(y[probs<.35].mean()) if (probs<.35).any() else None),
        high=dict(n=int((probs>.65).sum()),rate=float(y[probs>.65].mean()) if (probs>.65).any() else None))
def run():
    DEST.mkdir(exist_ok=True)
    groups=paths();data={}
    for k,ps in groups.items():
        path=DEST/(k+"-positions.json")
        if not path.exists():
            with ProcessPoolExecutor(max_workers=2) as pool:rows=[r for batch in pool.map(one,ps,chunksize=2) for r in batch]
            save(path,rows)
        data[k]=json.loads(path.read_text())
    tr=data["train"];y=np.array([r["secure"] for r in tr],float);m=fit(np.array([r["x"] for r in tr]),y)
    stats={k:assess(rs,m,y.mean()) for k,rs in data.items()}
    p=all(v["brier"]<v["constant_brier"] and v["low"]["n"]>=10 and v["high"]["n"]>=10 and v["high"]["rate"]-v["low"]["rate"]>.20 for k,v in stats.items() if k!="train")
    save(DEST/"predictor.json",dict(model=m,passed=p,method="At the first reported touch following an opponent possession, predict whether our team completes a pass to a teammate, scores, or is explicitly in control for five further simulation ticks within two seconds before a rival takes control or a stoppage. Inputs use positions and movement observed at the decision. Older medium fixtures were split by seed. The two latest paired sets are held out in full.",fixtures={k:len(v) for k,v in groups.items()},stats=stats))
    print(p,{k:(r["n"],round(r["brier"],3),round(r["constant_brier"],3),r["low"],r["high"]) for k,r in stats.items()},flush=True)
if __name__=="__main__":run()
