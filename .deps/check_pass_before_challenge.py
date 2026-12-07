"""Estimate whether a requested pass physically leaves the boot before another player touches it."""
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
import json
import sys

import numpy as np

from audit_scoreless_chances import DEST as HISTORIC
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import OUT as CONFIRM
from fit_clean_win_value import fit,probability
from fit_crowded_regain_warning import OUT as STUDY,fixtures
from early_ground_outlet import kick_features as vector
from match_store import load_match,save
from offside_attempt import initial_request
from trace_native_concessions import scan

OUT=STUDY/"pass-before-challenge"
KICKS={"p":"short pass","l":"long pass","h":"high pass"}




def events(job):
    path,folder=job;folder.mkdir(exist_ok=True)
    if (folder/path.name).is_file():native=json.loads((folder/path.name).read_text())
    else:native=scan((path,folder))
    g=load_match(path);rs=g["decisions"];assert native["score"]==g["score"]
    ts=native["touches"];times=[e["tick"] for e in ts];out=[]
    for i,r in enumerate(rs[:-16]):
        s=r["state"];key=r["reply"];n=s["active"]
        if key not in KICKS or n<=0 or s["ball"][0]>=0 or not initial_request(rs,i):continue
        x=vector(rs,i,key);result="no kick";arrival=None
        for z in ts[bisect_left(times,i):]:
            t=z["tick"]
            if t>=i+15 or rs[t]["state"]["mode"]!="normal" or rs[t]["state"]["score"]!=s["score"]:break
            if z["team"] or z["shirt"]!=n:
                result="rival first" if z["team"] else "teammate first";break
            if z["type"]=="kicked" and z["action"] in (*KICKS.values(),"shot","header"):
                result="matched" if z["action"]==KICKS[key] else "different kick";arrival=t-i;break
        out.append(dict(seed=g["seed"],tick=i,x=x,kind=result,delay=arrival))
    return out


def training_paths():
    fs=fixtures()
    return [(p,HISTORIC/"contacts") for p in fs["train"][:80]]


def fresh(stage):
    return [(p,p.parent/"physical-contacts") for p in sorted(CONFIRM.glob(stage+"-*/warning/match-*.json"))]


def performance(rows,head,cut):
    x=np.array([z["x"] for z in rows]);y=np.array([r["kind"]=="matched" for r in rows])
    p=probability(x,head);warn=p<cut
    return dict(requests=len(rows),matched=sum(y).item(),brier=float(((p-y)**2).mean()),
        warning=int(warn.sum()),warning_matches=int(y[warn].sum()),warning_rival_first=sum(bool(b) and r["kind"]=="rival first" for b,r in zip(warn,rows)),
        warning_forecast=float(p[warn].mean()) if warn.any() else None,other_matches=int(y[~warn].sum()))


def main(stage):
    OUT.mkdir(exist_ok=True);old=training_paths()
    frozen_json(OUT/"design.json",dict(method="Use the first open-play ground, high or long pass request by an outfielder in our own half, with a sixteen-tick exclusion for pending kicks. Count the requested native kick inside fifteen ticks before another player's touch or a stoppage. Train on sixty nonoverlapping archived hard fixtures and select the model and bottom-quartile warning cutoff on another twenty. Compare to pass type and rival distance alone on all forty fresh spaced-policy games, including clean games. Require a better Brier score and lower physical release rate among warned passes, with at least twenty warnings."))
    if stage=="first":
        with ProcessPoolExecutor(3) as pool:
            groups=[[r for batch in pool.map(events,paths) for r in batch] for paths in (old[:60],old[60:])]
        train,tune=groups
        x=np.array([r["x"] for r in train]);y=np.array([int(r["kind"]=="matched") for r in train])
        base=fit(x,y,4,12)
        options=[fit(x,y,x.shape[1],p) for p in (15,60,180)]
        best=min(options,key=lambda h:performance(tune,h,.5)["brier"])
        cut=float(np.quantile(probability(np.array([r["x"] for r in tune]),best),.25))
        frozen_json(OUT/"heads.json",dict(base=base,chosen=best,cut=cut,tuning=[performance(tune,h,cut) for h in (base,best)]))
    cfg=json.loads((OUT/"heads.json").read_text());paths=fresh(stage);assert len(paths)==40
    with ProcessPoolExecutor(3) as pool:rows=[r for batch in pool.map(events,paths) for r in batch]
    b,m=[performance(rows,cfg[k],cfg["cut"]) for k in ("base","chosen")]
    qualify=bool(m["brier"]<b["brier"] and 20<=m["warning"]<len(rows) and
                 m["warning_matches"]/m["warning"]<m["other_matches"]/(len(rows)-m["warning"]))
    report=dict(matches=len(paths),simple=b,movement=m,cut=cfg["cut"],qualified=qualify)
    save(OUT/(stage+".json"),report);print(report,flush=True)


if __name__=="__main__":main(sys.argv[1])
