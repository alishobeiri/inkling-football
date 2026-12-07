"""Test an outlet's chance of reaching its intended receiver times the value after receipt."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json

import numpy as np

from compare_clean_defenses import frozen_json
from estimate_paired_pass_returns import effect
from forecast_native_shots import fit, scores
from map_value_after_receiving import OUT as RECEIPTS, games
from match_store import load_match, save
from player_pass_value import family
from short_pass_projection import UNIT, projected
from shot_preparation import metres
from test_pass_value_by_receiver import fixtures, HISTORY, MATCHED, NEW, OUT as TABLE

OUT = TABLE / "completion-weighted-receiver-value"
TEST = ("fresh", "roles_new", NEW)
MODES = ("location", "role", "player")
PRIOR = 20


def zones(x, y):
    return ("back" if x < -18.1 else "front" if x > 18.1 else "middle",
            "central" if abs(y) < 11 else "channel" if abs(y) < 22 else "wide")


def levels(x,y,role,shirt):
    depth, lane=zones(x,y)
    return ["all",depth,f"{depth}/{lane}",f"{depth}/{lane}/{role}",f"{depth}/{lane}/{role}/{shirt}"]


def averaged(cells, keys, prior=PRIOR):
    value=0.
    for j,key in enumerate(keys):
        n,total=cells.get(key,(0,0))
        if n:
            value=(total+prior*value)/(n+prior) if j else total/n
    return value


def accumulate(cells,keys,value):
    for key in keys:
        cells[key][0]+=1
        cells[key][1]+=value


def audit_case(job):
    from audit_pass_value_receivers import audit
    stage,path=job
    root=TABLE if stage==NEW else MATCHED
    dest=OUT/"contacts"/path.name
    if not dest.exists():
        save(dest,audit((stage,path,root)))
    return json.loads(dest.read_text())


def read_case(job):
    stage,path,*roots=job
    root=roots[0] if roots else TABLE if stage==NEW else MATCHED
    g=load_match(path)
    [r]=json.loads((root/stage/path.name.replace("match-","seed-")).read_text())["records"]
    audit=json.loads((OUT/"contacts"/path.name).read_text())
    assert audit["tick"]==r["tick"] and audit["seed"]==r["seed"]==g["seed"]
    s=g["decisions"][r["tick"]]["state"]
    x,y=metres(s["ball"])
    rivals=[j for j,on in enumerate(s["theirs_active"]) if on]
    passer_room=min(dist((x,y),projected(s,"theirs",j,0)) for j in rivals)
    opts=[]
    for a,contact in zip(r["arms"],audit["options"],strict=True):
        n,kick,aim=a["shirt"],a["kick"],a["aim"]
        assert (contact["predicted"],contact["kick"],contact["aim"])==(n,kick,aim)
        rx,ry=projected(s,"ours",n,6)
        gap=min(dist((rx,ry),projected(s,"theirs",j,6)) for j in rivals)
        length=max(.01,dist((x,y),(rx,ry)))
        lane=min(dist((x+(rx-x)*f,y+(ry-y)*f),projected(s,"theirs",j,6*f)) for j in rivals for f in (.25,.5,.75))
        ux,uy=UNIT[aim]
        features=[length/30,(rx-x)/30,x/54.4,abs(y)/34,abs(ry)/34,min(gap,12)/6,
                  min(lane,10)/5,min(passer_room,10)/5,((rx-x)*ux+(ry-y)*uy)/length,
                  int(n==0),int(s["active"]==0)]
        for k in ("p","l","h"):
            features.extend([int(kick==k),int(kick==k)*length/30,int(kick==k)*int(aim==r["arms"][0]["aim"])])
        outcome=contact["outcome"]
        category="named" if outcome=="predicted teammate" else "intercept" if outcome=="opponent first" else "other"
        opts.append(dict(vector=features,cells=levels(rx,ry,family(s["ours_roles"][n]),n),
                         origin=zones(x,y)[0], category=category, thirty=a["thirty"],final=a["final"]))
    return dict(seed=g["seed"],pair=r["full_comparison"],opts=opts)


def probabilities(rows, feat_model, opp_model):
    x=np.array([o["vector"] for o in rows])
    named=1/(1+np.exp(-scores(x,feat_model)))
    other_pickoff=1/(1+np.exp(-scores(x,opp_model)))
    return np.column_stack([named,(1.-named)*other_pickoff,(1.-named)*(1.-other_pickoff)])


def design():
    OUT.mkdir(exist_ok=True)
    (OUT/"contacts").mkdir(exist_ok=True)
    jobs={k:[(k,p) for p in fixtures(k)] for k in (*HISTORY,*TEST)}
    used={p.stem for j in jobs.values() for _,p in j}
    source=[p for p in games() if p.stem not in used]
    assert len(source)==140 and len(used)==180
    frozen_json(OUT/"design.json",dict(attempt_training=[p.stem for k in HISTORY for _,p in jobs[k]],
        attempt_test=[p.stem for k in TEST for _,p in jobs[k]],receipt_training=[p.stem for p in source],
        prior=PRIOR,method="Rank six kick and heading choices using three outcomes. Estimate the probability of verified receipt by the named player (and, among the remaining attempts, an opponent reception) with fixed regularized logistic models using only pre-action geometry and button. Use 100 matched native positions for training. For verified success estimate 30-second goal difference from an independent pool of completed receptions, pooling by third, lane, then role and individual shirt with twenty parent pseudo-receptions. For opponent control or any other outcome including a missed kick use the historical 30-second goal difference of that outcome by origin third. This approximates the value at kick time using a 30-second window starting on receipt for the success term. On 80 disjoint, previously archived positions report proper probability error, mean squared goal-difference prediction error and paired actual goals for the chosen kick. Report short-pass-only results separately. For promotion require a positive lower match-bootstrap limit for 30-second goal difference versus the nearest short pass and no extra concessions, then test fresh full matches."))
    return jobs,source


def run():
    jobs,source=design()
    reuse_verified_contacts()
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(audit_case,[e for k in (*HISTORY,*TEST) for e in jobs[k]]))
    receipt_cells=defaultdict(lambda:[0,0])
    for p in source:
        d=json.loads((RECEIPTS/p.name.replace("match-","seed-")).read_text())
        for r in d["receipts"]:
            accumulate(receipt_cells,levels(r["x"],r["y"],r["family"],r["shirt"]),r["scored"]-r["conceded"])
    with ProcessPoolExecutor(max_workers=2) as pool:
        train=list(pool.map(read_case,[e for k in HISTORY for e in jobs[k]]))
        test=list(pool.map(read_case,[e for k in TEST for e in jobs[k]]))
    training=[o for r in train for o in r["opts"]]
    def classifier(rows,target):
        return fit(np.array([o["vector"] for o in rows]),np.array([int(o["category"]==target) for o in rows]))
    named=classifier(training,"named")
    opponent=classifier([o for o in training if o["category"]!="named"],"intercept")
    failures=defaultdict(lambda:[0,0])
    for o in training:
        if o["category"]!="named":
            c=o["category"];gf,ga=o["thirty"]
            accumulate(failures,[c,c+"/"+o["origin"]],gf-ga)
    save(OUT/"model.json",dict(receipt_cells=receipt_cells,other_returns=failures,
                               completion=named,interception_after_failed_target=opponent))
    held=[o for r in test for o in r["opts"]]
    p=probabilities(held,named,opponent)
    named_truth=np.array([o["category"]=="named" for o in held])
    null=np.mean([o["category"]=="named" for o in training])
    gfga=np.array([o["thirty"] for o in held]).reshape(len(test),6,2)
    net=gfga[:,:,0]-gfga[:,:,1]
    report=dict(train_attempts=len(training),heldout_attempts=len(held),receipt_training=receipt_cells["all"][0],
        observed_named=float(named_truth.mean()),predicted_named=float(p[:,0].mean()),
        brier=float(np.mean((p[:,0]-named_truth)**2)),constant_brier=float(np.mean((null-named_truth)**2)),scores={})
    index=np.arange(len(test))
    last_choice=None
    for m,mode in enumerate(("nearest",*MODES)):
        if m:
            values=[]
            for o,pr in zip(held,p):
                success=averaged(receipt_cells,o["cells"][:m+2])
                rest=[averaged(failures,[c,c+"/"+o["origin"]]) for c in ("intercept","other")]
                values.append(float(pr@np.asarray([success,*rest])))
            values=np.array(values).reshape(len(test),6)
        else:
            values=np.zeros_like(net)
        result={}
        for label,indices in (("all",list(range(6))),("short",[0,3])):
            choice=np.asarray(indices)[np.argmax(values[:,indices],axis=1)]
            goals=gfga[index,choice].sum(axis=0)
            result[label]=dict(changed=int(np.sum(choice!=0)),goals=goals.tolist(),effect=effect(net[index,choice]-net[:,0]))
            if label=="all":
                if last_choice is not None:
                    result[label]["changed_from_previous"]=int(np.sum(choice!=last_choice))
                last_choice=choice
        actual_full=[]
        reference_full=[]
        for j,r in enumerate(test):
            b=r["pair"] if values[j,r["pair"]]>values[j,0] else 0
            actual_full.append(r["opts"][b]["final"])
            reference_full.append(r["opts"][0]["final"])
        actual_full=np.asarray(actual_full)
        delta=actual_full-np.asarray(reference_full)
        result["through_final_whistle"]=dict(goals=actual_full.sum(axis=0).tolist(),effect=effect(delta[:,0]-delta[:,1]))
        if m:
            err=(values-net)**2
            result["mse"]=float(err.mean())
            if m>1:
                # Whole-match resampling, with each of its six matched actions kept together.
                delta=(err-last_err).mean(axis=1)
                rng=np.random.default_rng(5539)
                result["delta_mse_interval"]=np.quantile(delta[rng.integers(0,len(delta),(5000,len(delta)))].mean(axis=1),[.025,.975]).tolist()
            last_err=err
        report["scores"][mode]=result
    save(OUT/"results.json",report)
    print(json.dumps(report),flush=True)


def reuse_verified_contacts():
    for source in (TABLE.parent/"receiver-audit.json",TABLE/"new-recipients.json"):
        report=json.loads(source.read_text())
        for r in report["cases"]:
            frozen_json(OUT/"contacts"/f"match-{r['seed']}.json",r)


if __name__=="__main__":
    run()
