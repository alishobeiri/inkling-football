"""Measure the contribution of field location, playing role and within-role shirt identity."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import numpy as np

from compare_clean_defenses import frozen_json
from compare_pass_roles_in_matches import OUT
from estimate_paired_pass_returns import effect,net
from match_store import load_match,save
from measured_pass_value import estimate,zone
from paired_pass_returns import OUT as RETURNS
from player_context import ROLES
from player_pass_value import features
from replay_outlet_afterstates import files,HISTORY

MODES=("location","roles","identity")
PENALTIES=(4,16,64,256)


def samples(job):
    stage,path=job
    g=load_match(path)
    [r]=json.loads((RETURNS/stage/path.name.replace("match-","seed-")).read_text())["records"]
    s=g["decisions"][r["tick"]]["state"];arms=r["arms"]
    assert s["active"]==s["possession"][1] and s["possession"][0]==0 and len(arms)==6
    nearest=arms[0]["aim"]
    return dict(seed=g["seed"],tick=r["tick"],zone=zone(s["ball"][0]),passer=s["active"],roles=s["ours_roles"],
        alternatives=[o["shirt"] for o in arms],keys=[o["kick"] for o in arms],
        x={m:[features(s,o,nearest,m) for o in arms] for m in MODES},
        thirty=[o["thirty"] for o in arms],final=[o["final"] for o in arms],alt=r["full_comparison"])


def load(stages):
    records=[]
    for stage in stages:
        dest=OUT/(stage+"-action-features.json")
        if not dest.exists():
            ps=(sorted((OUT/"development/usual").glob("match-*.json")) if stage=="roles_new" else files(stage))
            assert len(ps)==(40 if stage=="fresh" else 20)
            with ProcessPoolExecutor(max_workers=3) as pool:
                rows=list(pool.map(samples,[(stage,p) for p in ps]))
            save(dest,rows)
        records.extend(json.loads(dest.read_text()))
    return records


def matrices(rows,mode):
    x=np.array([r["x"][mode] for r in rows])
    counts=np.array([r["thirty"] for r in rows])
    y=counts[:,:,0]-counts[:,:,1]
    return x-x.mean(axis=1,keepdims=True),y-y.mean(axis=1,keepdims=True)


def ridge(x,y,penalty):
    z=x.reshape(-1,x.shape[-1])
    return np.linalg.solve(z.T@z+penalty*np.eye(z.shape[1]),z.T@y.ravel())


def train():
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"ablation-design.json",dict(
        target="Net goals for our team in 300 simulator ticks after trying a pass. Center the six outcomes and predictors within the restored starting state to learn action differences. Use the nearest short pass as the reference for displaying values.",
        comparisons=list(MODES),penalties=list(PENALTIES),
        protocol="The first model sees origin, projected reception location, pass type, direction, distance and projected room. The second adds the observed passer and receiver roles and role interactions with position/action. The third adds within-role shirt contrasts for teammates sharing a role. Use five training folds grouped by seed to set ridge shrinkage by centered squared error, then freeze. Evaluate on the existing 40 held-out matches and 20 new match seeds. Compare paired goals, concessions and errors with match-cluster intervals; evaluate full time only on the two actually completed branches."))
    cases=load(HISTORY);ids=np.array([r["seed"] for r in cases]);assert len(set(ids))==len(ids)==100
    # Balanced deterministic folds span every source set and contain complete matches.
    folds=np.random.default_rng(12819).permutation(len(cases))%5
    old=json.loads((RETURNS/"table.json").read_text());assert set(old["training_seeds"])==set(ids)
    for m in MODES:
        x,y=matrices(cases,m);metrics={}
        for penalty in PENALTIES:
            residual=[]
            for fold in range(5):
                tr=folds!=fold
                w=ridge(x[tr],y[tr],penalty)
                residual.extend(np.mean((x[~tr]@w-y[~tr])**2,axis=1))
            metrics[penalty]=float(np.mean(residual))
        penalty=min(PENALTIES,key=lambda p:metrics[p])
        save(OUT/(m+"-model.json"),dict(role_position_version=1,mode=m,weights=ridge(x,y,penalty).tolist(),
             penalty=penalty,cv=metrics,training_seeds=ids.tolist(),baseline=old))
    print("frozen",len(cases),"match states",flush=True)


def interval(values):
    v=np.array(values)
    sampled=np.random.default_rng(1478).integers(0,len(v),(5000,len(v)))
    return np.quantile(v[sampled].mean(axis=1),[.025,.975]).tolist()


def evaluate(stages,name):
    cases=load(stages);table=json.loads((RETURNS/"table.json").read_text());models={}
    ids={r["seed"] for r in cases}
    assert len(ids)==len(cases) and not ids.intersection(table["training_seeds"])
    for mode in MODES:
        models[mode]=json.loads((OUT/(mode+"-model.json")).read_text())
        assert not ids.intersection(models[mode]["training_seeds"])
    vals={k:[] for k in ("nearest","old",*MODES)}
    for r in cases:
        vals["nearest"].append(np.zeros(6))
        vals["old"].append([estimate(table,r["zone"],j<3,k) for j,k in enumerate(r["keys"])])
        for mode,model in models.items():
            x=np.array(r["x"][mode]);vals[mode].append((x-x[0])@np.array(model["weights"]))
    stats={}; detail={}; scores=np.array([r["thirty"] for r in cases])
    label=scores[:,:,0]-scores[:,:,1];centered=label-label.mean(axis=1,keepdims=True)
    for key,p in vals.items():
        pred=np.asarray(p);choice=np.argmax(pred,axis=1)
        outcomes=scores[np.arange(len(cases)),choice]
        final=[];fc=[]
        for r,v in zip(cases,pred):
            alt=r["alt"];j=alt if v[alt]>v[0] else 0
            assert r["final"][j] is not None
            final.append(r["final"][j]);fc.append(j)
        final=np.array(final);error=np.mean((pred-pred.mean(axis=1,keepdims=True)-centered)**2,axis=1)
        stats[key]=dict(thirty=outcomes.sum(axis=0).tolist(),final=final.sum(axis=0).tolist(),
                        squared_error=float(error.mean()))
        detail[key]=(choice,fc,outcomes[:,0]-outcomes[:,1],final[:,0]-final[:,1],error)
    pairs={}
    for a,b in (("location","old"),("roles","location"),("identity","roles"),("roles","nearest")):
        u,v=detail[a],detail[b];de=u[4]-v[4]
        pairs[a+" vs "+b]=dict(changed=int(sum(u[0]!=v[0])),thirty=effect(u[2]-v[2]),
            final=effect(u[3]-v[3]),error_difference=float(de.mean()),error_interval=interval(de))
    shared=sum(any(r["alternatives"][i]!=r["alternatives"][i+3] and
                   r["roles"][r["alternatives"][i]]==r["roles"][r["alternatives"][i+3]]
                   for i in range(3)) for r in cases)
    record=dict(matches=len(cases),attempts=6*len(cases),scores=stats,contrasts=pairs,
                formations=len({tuple(r["roles"]) for r in cases}),same_role_different_shirt_positions=shared)
    save(OUT/(name+".json"),record)
    print(name,stats,"choices changed",pairs["roles vs location"]["changed"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="train":train()
    elif sys.argv[1]=="new":evaluate(("roles_new",),"new-seed-ablation")
    elif sys.argv[1]=="verify-new":
        from estimate_paired_pass_returns import verify
        ps=sorted((OUT/"development/usual").glob("match-*.json"))
        assert len(ps)==20
        with ProcessPoolExecutor(max_workers=3) as pool:
            checks=list(pool.map(verify,ps,["roles_new"]*len(ps)))
        save(OUT/"new-full-time-verified.json",checks)
    else:evaluate(("fresh",),"held-out-ablation")
