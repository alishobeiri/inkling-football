"""Estimate the engine's actual pass target using only information visible before a pass."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from attribute_native_offside_touches import OUT as NATIVE, fixtures
from compare_clean_defenses import frozen_json
from match_store import load_match,save
from native_pass_target import dist, geometry
from offside_attempt import initial_request
from passing_targets import held_key

OUT=NATIVE/"target-calibration"
BUTTON={"short pass":"p","long pass":"l","high pass":"h"}


def sample(arg):
    path,_=arg;g=load_match(path);rows=g["decisions"];seed=g["seed"]
    logged=json.loads((NATIVE/"pass-targets"/path.name).read_text())["passes"];records=[]
    for kick in logged:
        end=kick["tick"];n=kick["passer"];k=BUTTON[kick["action"]]
        if not n or kick["release_target"]<0:continue
        requests=[]
        for i in range(end,max(-1,end-26),-1):
            r=rows[i];s=r["state"]
            if s["score"]!=rows[end]["state"]["score"] or s["mode"]!="normal" or s["active"]!=n or s["possession"] not in ([0,n],[-1,-1]):break
            if r["reply"] in ("p","l","h","s"):requests.append(i)
        if not requests:continue
        i=requests[-1]
        if rows[i]["reply"]!=k or not initial_request(rows,i) or not held_key(rows[i]["state"]):continue
        x,mask,nominal,margins=geometry(rows,i,k)
        if not mask[kick["release_target"]]:continue
        records.append((x,mask,nominal,margins,kick["release_target"],kick.get("whistled",False),k,seed,i))
    return records


def fit(x,m,y,penalty):
    w=np.zeros(x.shape[-1]);first=np.zeros_like(w);second=first.copy()
    target=np.eye(11)[y]
    for step in range(1,351):
        error=dist(x,m,w)-target
        grad=np.einsum('ijk,ij->k',x,error)/len(y)+penalty*w
        first=.9*first+.1*grad;second=.999*second+.001*grad**2
        w-=.035*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1e-8)
    return w


def describe(data,p):
    _,_,nominal,margins,y,whistle,button,_,_=data
    pred=p.argmax(axis=1)
    # A fixed budget of alerts permits direct precision comparisons at equal frequency.
    groups={}
    risk=(p/(1+np.exp(-np.clip(margins,-20,20)))).sum(axis=1)
    base=margins[np.arange(len(y)),nominal]
    num=max(1,round(.10*len(y)))
    take=lambda score:np.argsort(-score,kind="stable")[:num]
    for b in ("p","l","h","all"):
        included=np.ones(len(y),dtype=bool) if b=="all" else button==b
        groups[b]=dict(passes=int(included.sum()),correct=int(((pred==y)&included).sum()),
                       nominal_correct=int(((nominal==y)&included).sum()))
    return dict(groups=groups,native_offsides=int(whistle.sum()),warnings=num,
                calls_in_top_risk=int(whistle[take(risk)].sum()),calls_in_nominal_top_risk=int(whistle[take(base)].sum()))


def main():
    OUT.mkdir(exist_ok=True)
    sets=list(fixtures())
    assert len(sets)==60
    folds={name:sets[i:i+20] for name,i in (("train",0),("tune",20),("test",40))}
    frozen_json(OUT/"design.json",dict(fixtures={n:[p.name for p,_ in v] for n,v in folds.items()},
        target="The engine-selected shirt at foot-to-ball contact on a genuine executed pass by the controlled outfielder. Input is the observed field when Inkling first requested that type of pass. All attempts with an identifiable request and direction count, including subsequent interceptions.",
        evaluation="Fit shared shirt probabilities on 20 games, select regularization on 20 disjoint games by log loss. On the last 20 compare accuracy to the deployed direction-to-receiver estimate. At the same 10 percent warning budget, compare actual native offsides identified using the forecast runner distribution and a five-tick offside line projection. Advance only with more correct target predictions, strictly more real calls and at least five true calls in these warnings."))
    data={}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for n,v in folds.items():
            records=[r for group in pool.map(sample,v) for r in group]
            data[n]=tuple(np.asarray(a) for a in zip(*records))
    x,m,_,_,y,*_=data["train"]
    mean=x[m].mean(axis=0);scale=np.maximum(.08,x[m].std(axis=0))
    def standardized(a):return np.clip((a-mean)/scale,-7,7)
    val,vm,_,_,vy,*_=data["tune"];best=None
    for penalty in (.001,.01,.05):
        w=fit(standardized(x),m,y,penalty);pr=dist(standardized(val),vm,w)
        loss=-np.log(pr[np.arange(len(vy)),vy]).mean()
        if best is None or loss<best[0]:best=(loss,w,penalty)
    _,w,penalty=best
    result={n:describe(v,dist(standardized(v[0]),v[1],w)) for n,v in data.items()}
    test=result["test"];all_=test["groups"]["all"]
    passed=(all_["correct"]>all_["nominal_correct"] and test["calls_in_top_risk"]>test["calls_in_nominal_top_risk"]
            and test["calls_in_top_risk"]>=5)
    np.savez_compressed(OUT/"target-estimator.npz",w=w,mean=mean,scale=scale)
    save(OUT/"result.json",dict(passed=passed,penalty=penalty,folds=result))
    print(passed,test,flush=True)

if __name__=="__main__":main()
