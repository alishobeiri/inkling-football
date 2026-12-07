"""Separate what the situation predicts from what changes when the direction button changes."""
import json,sys
import numpy as np

from collect_lead_touch_odds import OUT,files
from compare_clean_defenses import frozen_json
from match_store import save
from short_pass_projection import UNIT

KEYS=list(UNIT)
HEADS=("won","held","danger","gap")
PENALTIES=(15.,80.,300.)
THRESHOLDS=(.03,.07,.12,.2)


def unpack(group):
    rows=[r for p in files()[group] for r in json.loads((OUT/group/p.name).read_text())]
    seeds=np.array([r["seed"] for r in rows])
    b=np.array([r["base"] for r in rows])
    x=np.array([[r["x"][k] for k in KEYS] for r in rows])
    x-=x.mean(axis=1,keepdims=True)
    y=np.array([[[r["targets"][k][h] for h in HEADS] for k in KEYS] for r in rows])
    usual=np.array([KEYS.index(r["usual"]) for r in rows])
    return seeds,b,x,y,usual


def ridge(z,y,penalty):
    scale=np.maximum(.05,z.std(axis=0))
    w=z/scale
    return np.linalg.solve(w.T@w+penalty*np.eye(w.shape[1]),w.T@y)/scale[:,None]


def fit(b,x,y,penalty):
    mean=y.mean(axis=1)
    base=ridge(b,mean,30.)
    delta=ridge(x.reshape(-1,x.shape[-1]),(y-mean[:,None,:]).reshape(-1,len(HEADS)),penalty)
    return base,delta


def predict(b,x,model):
    base,delta=model
    p=(b@base)[:,None,:]+x@delta
    p[:,:,:3]=np.clip(p[:,:,:3],0,1);p[:,:,3]=np.maximum(0,p[:,:,3])
    return p


def errors(y,p):
    raw=((y-p)**2).mean(axis=(0,1))
    d=(y-y.mean(axis=1,keepdims=True))-(p-p.mean(axis=1,keepdims=True))
    within=(d**2).mean(axis=(0,1))
    return dict(brier={h:round(float(v),6) for h,v in zip(HEADS[:3],raw[:3])},
                contact_gap_mae_m=round(float(abs(y[:,:,3]-p[:,:,3]).mean()),4),
                within_state_mse={h:round(float(v),6) for h,v in zip(HEADS,within)})


def actions(p,usual,threshold):
    utility=p[:,:,1]-.6*p[:,:,2]
    best=utility.argmax(axis=1);idx=np.arange(len(best))
    return np.where(utility[idx,best]-utility[idx,usual]>threshold,best,usual)


def stats(y,keys,usual):
    ys=y[np.arange(len(keys)),keys]
    return dict(n=len(keys),changed=int(sum(keys!=usual)),**{h:int(v) for h,v in zip(HEADS[:3],ys[:,:3].sum(axis=0))})


def select():
    seeds,b,x,y,usual=unpack("train")
    candidates=[]
    for penalty in PENALTIES:
        oof=np.empty_like(y)
        for fold in range(5):
            held=seeds%5==fold
            oof[held]=predict(b[held],x[held],fit(b[~held],x[~held],y[~held],penalty))
        errors_oof=errors(y,oof)["within_state_mse"]
        candidates.append((errors_oof["held"]+.6*errors_oof["danger"],penalty,oof))
    _,penalty,oof=min(candidates,key=lambda c:c[0])
    old=stats(y,usual,usual);options=[]
    for threshold in THRESHOLDS:
        outcome=stats(y,actions(oof,usual,threshold),usual)
        if outcome["held"]>old["held"] and outcome["danger"]<=old["danger"] and outcome["changed"]>=24:
            options.append((outcome["held"]-old["held"]+.6*(old["danger"]-outcome["danger"]),threshold,outcome))
    best=max(options,key=lambda a:(a[0],a[1])) if options else None
    base,delta=fit(b,x,y,penalty)
    model=dict(keys=KEYS,heads=list(HEADS),base=base.tolist(),delta=delta.tolist(),
               threshold=best[1] if best else None,penalty=penalty)
    frozen_json(OUT/"model.json",model)
    report=dict(matches=len(set(seeds)),windows=len(seeds),usual=old,selected=best[2] if best else None,
                oof_error=errors(y,oof),strength=penalty)
    frozen_json(OUT/"training.json",report)
    return model


def evaluate(model):
    seeds,b,x,y,usual=unpack("held")
    base,delta=np.array(model["base"]),np.array(model["delta"])
    p=predict(b,x,(base,delta));prior=predict(b,x,(base,np.zeros_like(delta)))
    a,brier=errors(y,prior),errors(y,p)
    baseline=stats(y,usual,usual)
    selected=None if model["threshold"] is None else stats(y,actions(p,usual,model["threshold"]),usual)
    use=bool(selected and selected["held"]>baseline["held"] and selected["danger"]<=baseline["danger"] and
             brier["brier"]["held"]<a["brier"]["held"] and brier["within_state_mse"]["held"]<a["within_state_mse"]["held"])
    # The original direction prompt reports the simple inertial reach estimate.
    # It is stored as the raw reach quality times the first (constant) state feature.
    old_gap=np.array([[3*r["x"][k][44] for k in KEYS] for path in files()["held"]
                      for r in json.loads((OUT/"held"/path.name).read_text())])
    original_mae=float(np.abs(old_gap-y[:,:,3]).mean())
    detail={}
    for h in ("won","held","danger"):
        j=HEADS.index(h);bins=[]
        for low,high in ((0,.25),(.25,.5),(.5,.75),(.75,1.01)):
            mask=(p[:,:,j]>=low)&(p[:,:,j]<high)
            if mask.any():bins.append(dict(n=int(mask.sum()),mean_forecast=round(float(p[:,:,j][mask].mean()),3),
                                observed=round(float(y[:,:,j][mask].mean()),3)))
        detail[h]=bins
    report=dict(matches=len(set(seeds)),windows=len(seeds),usual=baseline,selected=selected,state_only=a,
                with_action=brier,original_motion_gap_mae_m=round(original_mae,4),calibration=detail,qualified=use)
    save(OUT/"validation.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="calibration"}),flush=True)


if __name__=="__main__":
    frozen_json(OUT/"fit-design.json",dict(heads=list(HEADS),penalties=list(PENALTIES),thresholds=list(THRESHOLDS),
        method="Train a state-only estimate of the mean over the eight directions, plus a regularized estimate of "
        "the difference for each button. Use separate five-fold seed groups for choosing penalty by centered error "
        "and cutoff by gained secure recoveries minus 0.6 times extra deep danger. Require at least 24 changed "
        "development decisions and no extra danger. On independent fixtures require positive gains in secure "
        "recoveries, no extra danger, and improved absolute AND within-position Brier score for secure possession."))
    model=select()
    if "--train" not in sys.argv:evaluate(model)
