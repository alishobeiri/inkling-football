"""Learn the incremental match value of a forward pass from paired final-whistle outcomes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

from audit_pre_receipt_motion import groups
from collect_forward_pass_returns import OUT as EXTRA
from compare_clean_defenses import frozen_json
from finish_forward_pass_returns import OUT as ROLLS
from forward_pass_value import coordinates, predictions as predict
from match_store import load_match,save
from play_crowded_warning import read

OUT=ROLLS/"match-value"
NAMES=["goals_for","goals_against","win","clean_win"]
WEIGHTS=np.array([1.,-1.5,.75,1.])


def outcomes(score):
    gf,ga=score
    return np.array([gf,ga,float(gf>ga),float(gf>ga and ga==0)])


def assemble(job):
    phase,path=job
    source=ROLLS/phase/path.name.replace("match-","seed-")
    cases=read(source)["records"]
    if not cases:return []
    rows=load_match(path)["decisions"];records=[]
    for r in cases:
        a,b=r["short"]["current"],r["short"]["read"]
        records.append(dict(seed=r["seed"],tick=r["tick"],x=coordinates(rows,r["tick"]),
            delta=(outcomes(r["loft"])-outcomes(r["current"])).tolist(),
            short_delta=[b["gf"]-a["gf"],b["ga"]-a["ga"]],
            current=r["current"],loft=r["loft"],loss_delta=int(b["own_half_loss"])-int(a["own_half_loss"])))
    return records


def fit(rows,penalty):
    x=np.array([r["x"] for r in rows]);y=np.array([r["delta"] for r in rows])
    counts=Counter(r["seed"] for r in rows);w=np.array([1/counts[r["seed"]] for r in rows]);w*=len(w)/w.sum()
    mu=np.average(x,axis=0,weights=w);scale=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),.15)
    z=np.clip((x-mu)/scale,-4,4);bias=np.average(y,axis=0,weights=w)
    betas=np.linalg.solve((z.T*w)@z+penalty*np.eye(z.shape[1]),(z.T*w)@(y-bias))
    return dict(mean=mu.tolist(),scale=scale.tolist(),bias=bias.tolist(),weights=betas.tolist())


def metrics(rows,picks):
    delta=np.array([r["delta"] for r in rows]);idx=np.asarray(picks,dtype=bool)
    chosen=(delta*idx[:,None]).sum(axis=0);counts=Counter(r["seed"] for r in rows)
    weighted=np.array([1/counts[r["seed"]] for r in rows])
    return dict(cases=len(rows),fixtures=len(counts),selected=int(idx.sum()),affected_fixtures=len({r["seed"] for r,b in zip(rows,idx,strict=True) if b}),
                change=dict(zip(NAMES,chosen.astype(int).tolist())),utility=float(chosen@WEIGHTS),
                utility_per_fixture=float(((delta@WEIGHTS)*idx*weighted).sum()/len(counts)),
                home_losses=sum(r["loss_delta"] for r,b in zip(rows,idx,strict=True) if b))


def improves(result):
    d=result["change"]
    return (result["selected"]>=5 and result["affected_fixtures"]>=4 and d["goals_against"]<=0 and
            d["goals_for"]-d["goals_against"]>=0 and d["win"]>=0 and d["clean_win"]>=0 and
            (d["goals_against"]<0 or d["clean_win"]>0) and result["utility_per_fixture"]>0)


def fixture_uncertainty(rows, picks):
    """Sample fixtures jointly so several counterfactuals from one game stay together."""
    clusters={}
    for row,use in zip(rows,picks,strict=True):
        clusters.setdefault(row["seed"],[]).append(np.asarray(row["delta"])*int(use))
    values=np.stack([np.mean(v,axis=0) for v in clusters.values()])
    draws=np.random.default_rng(814596).integers(len(values),size=(5000,len(values)))
    lower,upper=np.quantile(values[draws].mean(axis=1),[.025,.975],axis=0)
    return {name:dict(mean=float(mean),interval=[float(lo),float(hi)])
            for name,mean,lo,hi in zip(NAMES,values.mean(axis=0),lower,upper,strict=True)}


def main(design=False, model_only=False):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Compare each button against the exact same position, then score at full time. Fit separate ridge regressions for additional goals for, goals against, wins and clean wins from seventeen predecision features. Give each fixture equal total weight. Train on reference-screen and the thirty randomly allocated non-reference training matches. Select regularization 10/40/120 and a cutoff of 0, 0.4 or 0.8 weighted return on reference-first plus ten non-reference tuning fixtures. Reward extra goals for minus 1.5 times goals against plus 0.75 per win and 1 per clean win. A useful rule must hold or improve goals against, net goals, wins and clean wins, with strictly fewer goals against or more clean wins, five or more chosen lofts in four fixtures. Freeze before evaluating the 40 student-only hard fixtures and 20 independently allocated non-reference fixtures. Saved opportunities are sampled single interventions, never counted as separate full games."))
    if design:return
    gs=groups();split=read(EXTRA/"design.json")
    stages=(("train",[("screen",p) for p in gs["screen"]]+[("random",p) for p in gs["random"] if p.name in split["train"]]),
            ("tune",[("first",p) for p in gs["first"]]+[("random",p) for p in gs["random"] if p.name in split["tune"]]),
            ("held",[("second",p) for p in gs["second"]]),
            ("replication",[("random",p) for p in gs["random"] if p.name in split["holdout"]]))
    ids=[{p.name for _,p in jobs} for _,jobs in stages]
    assert sum(map(len,ids))==len(set.union(*ids))
    data={}
    with ProcessPoolExecutor(3) as pool:
        for name,jobs in stages:
            if model_only and name in ("held","replication"):continue
            f=OUT/(name+"-examples.json")
            if not f.exists():save(f,[r for rs in pool.map(assemble,jobs) for r in rs])
            data[name]=read(f)
    options=[]
    for l2 in (10,40,120):
        model=fit(data["train"],l2)
        values=predict([r["x"] for r in data["tune"]],model)@WEIGHTS
        for cut in (0,.4,.8):
            result=metrics(data["tune"],values>=cut)
            options.append((improves(result),result["utility_per_fixture"],float(l2),float(cut),model,result))
    ok,_,l2,cut,head,tuning=max(options,key=lambda v:(v[0],v[1],v[2],v[3]))
    frozen_json(OUT/"model.json",dict(head=head,cut=cut,l2=l2,tuning_qualified=bool(ok),tuning=tuning))
    if model_only:return
    reports={}
    for group,rows in data.items():
        pred=predict([r["x"] for r in rows],head)
        picks=pred@WEIGHTS>=cut
        policy=metrics(rows,picks)
        short=np.array([r["short_delta"] for r in rows]);y=np.array([r["delta"] for r in rows])
        n30=short[:,0]-short[:,1];terminal=y[:,0]-y[:,1]
        reports[group]=dict(rule=policy,always_loft=metrics(rows,[True]*len(rows)),passed=bool(ok and improves(policy)),
            short_and_final_opposite=int(np.sum(n30*terminal<0)),short_score_tied_final_different=int(np.sum((n30==0)&(terminal!=0))),
            nonzero_final_delta=int(np.sum(terminal!=0)),terminal_margin_mae=float(np.abs(terminal-(pred[:,0]-pred[:,1])).mean()),
            fixture_bootstrap=fixture_uncertainty(rows,picks))
    save(OUT/"report.json",reports)
    print("Tuning qualified",ok,"regularization",l2,"cutoff",cut,flush=True)
    for k,v in reports.items():print(k,v["rule"],v["passed"],flush=True)


if __name__=="__main__":main("--design" in sys.argv,"--model-only" in sys.argv)
