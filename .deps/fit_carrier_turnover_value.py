"""Estimate one-second turnover risk when the default carrier menu offers a forward run."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from audit_pre_receipt_motion import groups,OUT as STUDY
from compare_clean_defenses import frozen_json
from fit_clean_win_value import fit,probability
from early_ground_outlet import carry_features as predictors
from match_store import load_match,save
from play_crowded_warning import read
from player_context import messages_at
from sampling_protocol import displayed_keys
from phase_controls import keys_for,options

OUT=STUDY/"forward-carry-value"
BUTTONS=("6","p","l","h","r")
def example(p):
    g=load_match(p);rs=g["decisions"];last=-100;shirt=None;out=[]
    keys=keys_for(*options(g["features"]))
    for i,r in enumerate(rs[:-12]):
        s=r["state"];n=s["active"]
        if s["score"][1]:break
        if s["mode"]!="normal" or s["possession"]!=[0,n] or not n:shirt=None;continue
        if s["ball"][0]>=0 or r["reply"] not in BUTTONS or (n==shirt and i-last<10):continue
        if set(r)-{"state","frame","reply","action"}:continue
        text=messages_at(g,i)[-1]["content"]
        if "From past demonstrations" not in text or "our carrier" not in text:continue
        menu=list(displayed_keys(text,keys))
        if "6" not in menu or len(menu)!=2:continue
        other=next(c for c in menu if c!="6")
        if other not in BUTTONS:continue
        last=i;shirt=n
        loss=False;recv=False
        for j in range(i+1,i+11):
            z=rs[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"]:break
            if z["possession"][0]==1:loss=z["ball"][0]<0;break
            if z["possession"][0]==0 and z["possession"][1]!=n:recv=True;break
        out.append(dict(tick=i,seed=g["seed"],key=r["reply"],other=other,loss=loss,receive=recv,
                        x=predictors(rs,i,r["reply"])))
    return out
def matrix(rows):
    return np.array([r["x"] for r in rows]),np.array([r["loss"] for r in rows],dtype=int)
def measures(rows,model,cut):
    x,y=matrix(rows);p=probability(x,model);warn=p>=cut
    return dict(n=len(rows),lost=int(y.sum()),brier=round(float(((p-y)**2).mean()),4),
                warnings=int(warn.sum()),warn_losses=int(y[warn].sum()),others=int((~warn).sum()),other_losses=int(y[~warn].sum()),
                mean_prediction=round(float(p.mean()),3),observed=round(float(y.mean()),3))
def main():
    OUT.mkdir(exist_ok=True);gs=groups()
    frozen_json(OUT/"design.json",dict(groups={g:[p.name for p in ps] for g,ps in gs.items()},method="Use normal own-half controls before conceding when the unmodified carrier menu supplies right plus a pass or sprint. At most one example per second during the same possession. The label is opponent control in our half in the next second before a teammate takes over or a stoppage. Learn from recorded native choices; check the risk on selected forward carries independently. This estimates risks under the observed policy, not unobserved action effects. Fit on screen, tune on first, check second and random independently."))
    allrows={}
    for k,ps in gs.items():
        f=OUT/(k+"-examples.json")
        if not f.exists():
            with ProcessPoolExecutor(3) as pool:save(f,[r for rows in pool.map(example,ps) for r in rows])
        allrows[k]=read(f)
    train=allrows["screen"];tune=[r for r in allrows["first"] if r["key"]=="6"];x,y=matrix(train)
    base=fit(x,y,8,14);candidates=[fit(x,y,x.shape[1],p) for p in (10,40,120)]
    head=min(candidates,key=lambda m:measures(tune,m,.5)["brier"]);cut=float(np.quantile(probability(matrix(tune)[0],head),.8))
    frozen_json(OUT/"model.json",dict(simple=base,chosen=head,cut=cut))
    report={}
    for k in ("first","second","random"):
        rs=[r for r in allrows[k] if r["key"]=="6"]
        a,b=[measures(rs,m,cut) for m in (base,head)]
        report[k]=dict(simple=a,geometry=b,passed=b["brier"]<a["brier"] and b["warnings"]>=25 and
                       b["warn_losses"]/b["warnings"]>2*b["other_losses"]/max(1,b["others"]))
    save(OUT/"report.json",report);print(json.dumps(report),flush=True)
if __name__=="__main__":main()
