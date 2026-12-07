"""Measure the ranking within the same football state on untouched match seeds."""
from collections import defaultdict
import json
import numpy as np
from compare_clean_defenses import frozen_json
from forecast_native_shots import fit,scores
from match_store import load_match,save
from passing_target_comparison import probability,opening
from replay_passing_targets import OUT,STAGES,paths


def records(stage):
    groups=[r for path in sorted((OUT/stage).glob("seed-*.json")) for r in json.loads(path.read_text())["records"]]
    plans=json.loads((OUT/(stage+"-positions.json")).read_text())
    assert len(groups)==sum(len(p["positions"]) for p in plans)
    return groups


def arms(rs):
    return [(opt,a) for r in rs for opt,a in zip(r["event"]["options"],r["arms"],strict=True)]


def train(rs):
    pairs=arms(rs);models={}
    for name in ("named_kept","team_kept","selected"):
        cases=[(o,a) for o,a in pairs if name!="selected" or a["kick"] is not None]
        models[name]=fit(np.array([o["vector"] for o,a in cases]),np.array([a[name] for o,a in cases],float))
    return models


def variants(rs,base):
    cases=arms(rs)
    kicked=[(o,a) for o,a in cases if a["kick"] is not None]
    conditional=fit(np.array([o["vector"] for o,a in kicked]),np.array([a["named_kept"] for o,a in kicked],float))
    x=np.array([o["vector"] for o,a in cases]);y=np.array([a["named_kept"] for o,a in cases],float)
    release=fit(x,np.array([a["kick"] is not None for o,a in cases],float))
    # Factor out the shared state when comparing a successful route to a failed one.
    differences=[]
    for r in rs:
        same=list(zip(r["event"]["options"],r["arms"]))
        for a,good in same:
            for b,bad in same:
                if good["named_kept"] and not bad["named_kept"]:
                    differences.append(np.array(a["vector"])-np.array(b["vector"]))
    d=np.array(differences)
    paired=fit(np.vstack([d,-d]),np.r_[np.ones(len(d)),np.zeros(len(d))])
    z=scores(x,paired);scale=fit(z[:,None],y)
    # Keep the exact paired standardization and calibrate its logits on training data.
    paired_model=dict(paired=paired,calibration=scale)
    return {"single":base["named_kept"],"two_stage":dict(release=release,retained_after_kick=conditional),
            "paired":paired_model}


def rank(rs,models,cut):
    reports=[]
    for r in rs:
        opts=r["event"]["options"];choices=r["arms"]
        pred=[probability(o,models["named_kept"]) for o in opts]
        top=max(range(len(opts)),key=lambda k:pred[k])
        other=sorted(pred,reverse=True)[1]
        selections=dict(rank=top,nearest=min(range(len(opts)),key=lambda k:opts[k]["length"]),
                        space=max(range(len(opts)),key=lambda k:opts[k]["gap"]),
                        below=min(range(len(opts)),key=lambda k:pred[k]))
        pairs=[float((pred[i]>pred[j])+.5*(pred[i]==pred[j])) for i,a in enumerate(choices) if a["named_kept"]
               for j,b in enumerate(choices) if not b["named_kept"]]
        report=dict(seed=r["event"]["seed"],tick=r["event"]["tick"],options=len(opts),field=r["event"]["field"],
                    strong=pred[top]-other>=cut,discriminating=bool(pairs),pairwise=sum(pairs)/len(pairs) if pairs else None,
                    mean=sum(a["named_kept"] for a in choices)/len(choices))
        for m,k in selections.items():
            a=choices[k]
            report[m]=dict(shirt=opts[k]["shirt"],prob=pred[k],keep=int(a["named_kept"]),team=int(a["team_kept"]),
                           selected=int(a["selected"]),kicked=int(a["kick"] is not None),progress=opts[k]["progress"])
        reports.append(report)
    return reports


def summarize(rows):
    c=dict(positions=len(rows),trials=sum(r["options"] for r in rows),matches=len({r["seed"] for r in rows}),
           informative=sum(r["discriminating"] for r in rows))
    def mean(v):return float(np.mean(v)) if v else None
    c["pairwise"]=mean([r["pairwise"] for r in rows if r["discriminating"]]);c["uniform"]=mean([r["mean"] for r in rows])
    for m in ("rank","space","nearest","below"):
        c[m]={k:sum(r[m][k] for r in rows) for k in ("keep","team","selected","kicked")}
        c[m]["progress"]=mean([r[m]["progress"] for r in rows])
    # Resample complete match clusters, keeping every counterfactual from a state together.
    clusters=defaultdict(list)
    for r in rows:clusters[r["seed"]].append(r)
    if rows:
        for m in ("nearest","space","below"):
            delta=np.array([[sum(r["rank"]["keep"]-r[m]["keep"] for r in group),len(group)] for group in clusters.values()])
            rng=np.random.default_rng(42)
            sample=delta[rng.integers(0,len(delta),(4000,len(delta)))].sum(axis=1)
            c[m]["difference_interval"]=np.quantile(sample[:,0]/sample[:,1],[.025,.975]).tolist()
    return c


def displayed_pairs(rs,stage,cfg):
    by=defaultdict(list)
    for r in rs:by[r["event"]["seed"]].append(r)
    trials=[]
    for path in paths(stage):
        g=load_match(path)
        for r in by[g["seed"]]:
            e=r["event"]
            choice=opening(g["decisions"],e["tick"],e["base"],cfg)
            if not choice:continue
            shirts=list(choice[1]["options"].values())
            a,b=[next(v for v in r["arms"] if v["shirt"]==shirt) for shirt in shirts]
            trials.append(dict(seed=g["seed"],tick=e["tick"],higher=int(a["named_kept"]),lower=int(b["named_kept"]),
                               higher_team=int(a["team_kept"]),lower_team=int(b["team_kept"])))
    return trials


def freeze():
    training=records("training_early")+records("training_later")
    models=train(training)
    tune=records("development");choices=variants(training,models);performance={}
    for method,model in choices.items():
        trial=rank(tune,dict(models,named_kept=model),0)
        performance[method]=[sum(r["rank"]["keep"] for r in trial),
            float(np.mean([r["pairwise"] for r in trial if r["discriminating"]]))]
    method=max(choices,key=lambda k:performance[k]);models["named_kept"]=choices[method]
    ranked=rank(tune,models,0)
    # Calibrate a coarse confidence label only on the development matches.
    chosen=.15
    for cut in (.10,.15,.20,.25):
        subset=[r for r in rank(tune,models,cut) if r["strong"]]
        if len(subset)>=20 and sum(r["rank"]["keep"] for r in subset)/len(subset)>=.65:
            chosen=cut;break
    cfg=dict(models=models,margin=chosen)
    frozen_json(OUT/"frozen-ranking.json",cfg)
    save(OUT/"tuning-ranking.json",dict(all=summarize(ranked),margin=chosen,method=method,alternatives=performance))
    return cfg


def validate():
    cfg=json.loads((OUT/"frozen-ranking.json").read_text());models=cfg["models"]
    all_rows=[];by={};raw=[];shown=[]
    used={r["event"]["seed"] for s in STAGES[:3] for r in records(s)}
    for s in STAGES[3:]:
        rs=records(s);seeds={r["event"]["seed"] for r in rs};assert len(seeds)==20 and not seeds&used;used|=seeds
        rows=rank(rs,models,cfg["margin"]);all_rows.extend(rows);by[s]=summarize(rows);raw+=arms(rs)
        shown+=displayed_pairs(rs,s,cfg)
    all_=summarize(all_rows);strong=summarize([r for r in all_rows if r["strong"]])
    passed=all_["nearest"]["difference_interval"][0]>0 and all_["space"]["difference_interval"][0]>0 and all_["pairwise"]>.6
    print("passing target validation",passed,all_,flush=True)
    reliable=[a for o,a in raw if a["kick"] and probability(o,models["selected"])>=.75]
    routing=dict(confident_kicks=len(reliable),selected=sum(a["selected"] for a in reliable),
                 received=sum(a["first"]==a["shirt"] for a in reliable))
    paired=dict(positions=len(shown),matches=len({v["seed"] for v in shown}),higher=sum(v["higher"] for v in shown),
                lower=sum(v["lower"] for v in shown),higher_only=sum(v["higher"]>v["lower"] for v in shown),
                lower_only=sum(v["lower"]>v["higher"] for v in shown),both_failed=sum(not(v["higher"] or v["lower"]) for v in shown))
    save(OUT/"held-out-ranking.json",dict(all=all_,strong=strong,groups=by,routing=routing,displayed=paired,
             passed=passed,positions=all_rows))


if __name__=="__main__":
    import sys
    if sys.argv[1]=="freeze":freeze()
    else:validate()
