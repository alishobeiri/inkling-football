"""Distill when the football reference would loft forward instead of Inkling's habitual carry."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from audit_pre_receipt_motion import groups
from compare_clean_defenses import frozen_json
from fit_clean_win_value import fit,probability
from label_hard_carrier_decisions import OUT as LABEL
from forward_pass_value import scene
from match_store import load_match,save
from play_crowded_warning import read
OUT=LABEL/"forward-loft"
def examples(job):
    group,p=job
    rows=load_match(p)["decisions"];examples=[]
    for r in read(LABEL/group/p.name):
        result=scene(rows,r["tick"])
        if result:
            x,rec,head,_=result
            # Only learn a high pass that is compatible with the observed forward aim.
            y=r["button"]=="h" and (r["aim"] is None or r["aim"]==head)
            examples.append(dict(x=x,y=y,seed=int(p.stem[6:]),tick=r["tick"]))
    return examples
def stats(rows,h,cut):
    x=np.array([r["x"] for r in rows]);y=np.array([r["y"] for r in rows]);p=probability(x,h);positive=p>=cut
    return dict(n=len(rows),teacher_lofts=int(y.sum()),brier=float(((p-y)**2).mean()),offered=int(positive.sum()),
                teacher_agrees=int(y[positive].sum()))
def main():
    assert (LABEL/"report.json").is_file()
    OUT.mkdir(exist_ok=True);gs=groups()
    frozen_json(OUT/"design.json",dict(train="screen",tune="first",held="second",method="Fit a conditional forward-loft recommendation to the reference's predecision instructions on actual hard Inkling states. Only consider a currently held forward heading, projected onside outfield recipient and at least eight metres of progress. Use observations only. Predict a high pass compatible with the held heading. Select regularization on forty tuning matches. Before a hosted test require better held Brier accuracy than a depth-width-pressure model and above-population teacher agreement on at least ten alerts."))
    data={}
    with ProcessPoolExecutor(3) as pool:
        for k in ("screen","first","second"):data[k]=[r for batch in pool.map(examples,[(k,p) for p in gs[k]]) for r in batch]
    x=np.array([r["x"] for r in data["screen"]]);y=np.array([r["y"] for r in data["screen"]])
    base=fit(x,y,3,5);models=[fit(x,y,x.shape[1],p) for p in (5,20,75)];best=min(models,key=lambda h:stats(data["first"],h,.5)["brier"])
    cut=float(np.quantile(probability(np.array([r["x"] for r in data["first"]]),best),.7))
    frozen_json(OUT/"model.json",dict(base=base,chosen=best,cut=cut))
    report={}
    for k,rs in data.items():
        a,b=[stats(rs,h,cut) for h in (base,best)];passed=b["brier"]<a["brier"] and b["offered"]>=10 and b["teacher_agrees"]/b["offered"]>b["teacher_lofts"]/b["n"]
        report[k]=dict(simple=a,learned=b,passed=bool(passed))
    save(OUT/"report.json",report);print(report,flush=True)
if __name__=="__main__":main()
