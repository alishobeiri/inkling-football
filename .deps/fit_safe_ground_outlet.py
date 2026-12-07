"""Predict an actual completed and retained ground outlet, including failed kick requests."""
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from audit_pre_receipt_motion import OUT as STUDY
from check_pass_before_challenge import OUT as RELEASE,training_paths,fresh
from compare_clean_defenses import frozen_json
from fit_clean_win_value import fit,probability
from early_ground_outlet import outlet_features as facts
from match_store import load_match,save
from offside_attempt import initial_request
from pass_release_routes import route
from passing_targets import held_key
from play_crowded_warning import read
from trace_native_concessions import scan

OUT=STUDY/"retained-ground-outlet"
def extract(job):
    p,folder=job;folder.mkdir(exist_ok=True,parents=True);native=scan((p,folder));g=load_match(p);rs=g["decisions"];ts=native["touches"];times=[e["tick"] for e in ts];out=[]
    head=read(RELEASE/"heads.json")["chosen"]
    for i,r in enumerate(rs[:-40]):
        s=r["state"];n=s["active"]
        if not n or r["reply"]!="p" or s["ball"][0]>=0 or not initial_request(rs,i):continue
        heading=held_key(s)
        if not heading:continue
        target=route(s,heading,"p")
        if not target:continue
        stop=next((k for k in range(i+1,i+40) if rs[k]["state"]["mode"]!="normal" or rs[k]["state"]["score"]!=s["score"]),i+40)
        touches=ts[bisect_left(times,i):bisect_left(times,min(i+31,stop))]
        first=next((e for e in touches if e["team"] or e["shirt"]!=n),None)
        kick=next((e for e in touches if e["tick"]<i+15 and e["team"]==0 and e["shirt"]==n and e["action"]=="short pass" and e["type"]=="kicked" and (first is None or e["ms"]<first["ms"])),None)
        done=bool(kick and first and not first["team"] and first["shirt"]!=0)
        secure=False
        if done:
            streak=0
            for j in range(first["tick"]+1,min(stop,first["tick"]+9)):
                side=rs[j]["state"]["possession"][0]
                if side==1:break
                streak=streak+1 if side==0 else 0
                if streak>=3:secure=True;break
        out.append(dict(seed=g["seed"],tick=i,x=facts(rs,i,head,target),kick=bool(kick),completed=done,retained=secure))
    return out
def metrics(rs,model):
    x=np.array([r["x"] for r in rs]);y=np.array([r["retained"] for r in rs]);p=probability(x,model)
    return dict(n=len(rs),retained=int(y.sum()),brier=round(float(((p-y)**2).mean()),5),mean=round(float(p.mean()),3))
def main():
    OUT.mkdir(exist_ok=True);gs={"train":training_paths()[:60],"tune":training_paths()[60:],"first":fresh("first"),"second":fresh("second")}
    frozen_json(OUT/"design.json",dict(groups={g:[p.name for p,f in ps] for g,ps in gs.items()},
        method="At every first short-pass request with a known heading by an outfielder in our half, label a success only if the native engine kicks before another player touches, a teammate other than the keeper touches next within three seconds, and our team controls three consecutive ticks within 0.8 seconds of that reception before the opponent. Compare request-time geometry, body motion and swept interception margin against a calibrated physical-release-only baseline. Train sixty previous hard fixtures, tune twenty, test separately on two newer forty-game hard sets."))
    groups2={}
    for name,ps in gs.items():
        dest=OUT/(name+"-examples.json")
        if not dest.exists():
            with ProcessPoolExecutor(3) as pool:save(dest,[r for rr in pool.map(extract,ps) for r in rr])
        groups2[name]=read(dest)
    train=groups2["train"];x=np.array([r["x"] for r in train]);y=np.array([r["retained"] for r in train])
    simple=fit(x,y,1,4);models=[fit(x,y,x.shape[1],k) for k in (15,50,150)]
    best=min(models,key=lambda h:metrics(groups2["tune"],h)["brier"]);cut=float(np.quantile(probability(np.array([r["x"] for r in groups2["tune"]]),best),.75))
    frozen_json(OUT/"model.json",dict(release=simple,chosen=best,cut=cut))
    out={}
    for k in ("tune","first","second"):
        rs=groups2[k];base=metrics(rs,simple);full=metrics(rs,best);pred=probability(np.array([r["x"] for r in rs]),best)
        high=[r for r,v in zip(rs,pred) if v>=cut];low=[r for r,v in zip(rs,pred) if v<cut]
        rates={n:dict(n=len(rr),retained=sum(r["retained"] for r in rr),kicks=sum(r["kick"] for r in rr)) for n,rr in (("higher",high),("rest",low))}
        good=full["brier"]<base["brier"] and len(high)>=20 and np.mean([r["retained"] for r in high])>np.mean([r["retained"] for r in low])
        out[k]=dict(simple=base,geometry=full,bands=rates,passed=bool(good))
    save(OUT/"report.json",out);print(out,flush=True)
if __name__=="__main__":main()
