"""Learn and test advance warnings of an actual shot by the current opposing ball carrier."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import numpy as np
from compare_clean_defenses import frozen_json
from match_store import load_match,save
from shot_preparation import facts
from trace_native_concessions import OUT as PARENT,source

OUT=PARENT/"shot-preparation"
GROUPS=("training_early","training_later","development","confirmation","official","test_new")

def extract(job):
    stage,p=job;g=load_match(p);rows=g["decisions"]
    native=json.loads((PARENT/stage/p.name).read_text())
    shots={e["tick"]:e["shirt"] for e in native["touches"] if e["team"]==1 and e["action"]=="shot" and e["type"]=="kicked"}
    x=[];meta=[]
    for i,r in enumerate(rows):
        f=facts(rows,i)
        if f is None:continue
        n=r["state"]["possession"][1];shot=-1
        for j in range(i,min(i+13,len(rows))):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=r["state"]["score"] or z["possession"] not in ([1,n],[-1,-1]):break
            if shots.get(j)==n:
                shot=j;break
        x.append(f);meta.append([g["seed"],i,n,shot])
    return x,meta,len(shots)

def load(stage):
    f=OUT/(stage+".npz")
    if not f.exists():
        jobs=[(stage,p) for p in sorted(source(stage).glob("match-*.json"))]
        assert len(jobs)==20
        with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(extract,jobs))
        x=np.asarray([r for a,_,_ in rows for r in a]);meta=np.asarray([r for _,a,_ in rows for r in a])
        np.savez_compressed(f,x=x,meta=meta,total=sum(z for _,_,z in rows))
    with np.load(f) as a:return a["x"],a["meta"],int(a["total"])

def fit(x,y):
    mean=x.mean(axis=0);scale=x.std(axis=0).clip(.08)
    z=np.column_stack([np.ones(len(x)),np.clip((x-mean)/scale,-6,6)])
    w=np.zeros(z.shape[1]);w[0]=np.log(y.mean()/(1-y.mean()))
    regular=np.eye(len(w))*0.001;regular[0,0]=0
    def loss(coef):
        logits=z@coef
        return np.mean(np.logaddexp(0,logits)-y*logits)+.5*coef@regular@coef
    for _ in range(60):
        p=1/(1+np.exp(-np.clip(z@w,-25,25)))
        grad=z.T@(p-y)/len(y)+regular@w
        hess=(z.T*(p*(1-p)))@z/len(y)+regular
        if max(abs(grad))<1e-7:break
        delta=np.linalg.solve(hess,grad);rate=1.;old=loss(w)
        while loss(w-rate*delta)>old-1e-4*rate*(grad@delta):
            rate*=.5
            assert rate>1e-9
        w-=rate*delta
    assert max(abs(grad))<1e-6 and loss(w)<loss(np.zeros_like(w))
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist())

def scores(x,model):
    w=np.asarray(model["weights"]);return np.clip((x-model["mean"])/model["scale"],-6,6)@w[1:]+w[0]

def events(meta,pred,cut):
    last={};es=[]
    for seed,i,n,t in meta[pred>=cut]:
        token=(int(seed),int(n))
        if i-last.get(token,-100)<18:continue
        last[token]=i
        es.append(dict(seed=int(seed),tick=int(i),carrier=int(n),shot=int(t)))
    return es

def metrics(es,total):
    hits={(e["seed"],e["shot"]) for e in es if e["shot"]>=e["tick"]+3}
    return dict(warnings=len(es),early_shots=len(hits),shots=total,
                early_precision=len(hits)/max(1,len(es)),early_recall=len(hits)/max(1,total))

def select(data,pred):
    _,m,total=data;choices=[]
    for cut in np.unique(np.quantile(pred,np.linspace(.5,.998,151))):
        s=metrics(events(m,pred,cut),total)
        if s["warnings"]<=40 and s["early_precision"]>=.30:choices.append((s["early_shots"],s["early_precision"],cut))
    return float(max(choices)[2]) if choices else float(np.max(pred)+.01)

def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(groups={s:[p.name for p in sorted(source(s).glob("match-*.json"))] for s in GROUPS},
        method="Train a regularized logistic shot forecast on 60 earlier medium games. Only current and earlier observed positions, movement, and opponent possession are inputs. A label is a deliberate native shot by that carrier within the next 1.2 simulated seconds before a restart or another player takes possession. Tune both the learned warning and a simple distance-to-goal warning on another 20 games. Each gets at most two alerts per game on average at 30% precision for shots still at least 0.3 seconds away. Compare both frozen warnings on two disjoint 20-match cohorts. Require at least eight timely shot warnings in each, more timely shots pooled than the distance rule, and at least as high pooled precision before trying a new defensive action prompt."))
    sets={s:load(s) for s in GROUPS}
    x=np.concatenate([sets[s][0] for s in GROUPS[:3]]);y=np.concatenate([sets[s][1][:,3]>=0 for s in GROUPS[:3]])
    model=fit(x,y);tune=sets["confirmation"];threshold=select(tune,scores(tune[0],model));distance=select(tune,-tune[0][:,0])
    reports={}
    for name,(x,m,n) in sets.items():
        a=events(m,scores(x,model),threshold);b=events(m,-x[:,0],distance)
        reports[name]=dict(forecast=metrics(a,n),distance=metrics(b,n))
        save(OUT/(name+"-warnings.json"),a)
    hold=[reports[s] for s in ("official","test_new")]
    a,b=[(sum(r[k]["early_shots"] for r in hold),sum(r[k]["warnings"] for r in hold)) for k in ("forecast","distance")]
    passed=all(r["forecast"]["early_shots"]>=8 for r in hold) and a[0]>b[0] and a[0]/max(a[1],1)>=b[0]/max(b[1],1)
    save(OUT/"model.json",dict(**model,cut=threshold));save(OUT/"validation.json",dict(passed=passed,threshold=threshold,distance_m=-distance,groups=reports))
    print(passed,reports["official"],reports["test_new"],flush=True)

if __name__=="__main__":main()
