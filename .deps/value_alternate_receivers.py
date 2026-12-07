"""Give each plausible teammate a share of a pass's expected continuation value."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import sys

import numpy as np

from check_frozen_receiver_ranking import OUT as FRESH, sources
from compare_clean_defenses import frozen_json
from estimate_paired_pass_returns import effect
from forecast_native_shots import fit, scores
from match_store import load_match, save
from onside_passing import POWER
from player_pass_value import family
from score_expected_receiver_returns import OUT as BASE, TEST, accumulate, averaged, levels, probabilities, read_case
from short_pass_projection import projected, ranked_receivers
from test_pass_value_by_receiver import fixtures, HISTORY, MATCHED, NEW, OUT as TABLE

OUT=BASE/"multiple-receivers"


def design():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(base_sha256=sha256((BASE/"model.json").read_bytes()).hexdigest(),
        method="Keep the frozen forecasts of the named player and direct interception. Split the remaining probability into "
        "completion to another teammate and all other endings with one regularized logistic model. Among other teammates "
        "give each rank in the pre-kick directional target ordering its actual frequency at training contacts, broken down by "
        "kick type and smoothed by twelve examples with the pooled rank frequencies. Use the same player-and-zone receipt "
        "value for each possible receiver. For other endings use their 30-second net goals by originating third. Fit the new "
        "terms on the original 600 attempts only. Compare against the single-receiver score and nearest short pass on the "
        "archived 80 positions and on the still-blinded 40-position prospective test. To try in full matches require a positive "
        "lower bound of the paired 95 percent interval and no extra concessions over each reference in the prospective test."))


def record(job):
    group,p,root=job
    baseline=read_case(job)
    g=load_match(p)
    [r]=json.loads((root/group/p.name.replace("match-","seed-")).read_text())["records"]
    contact=json.loads((BASE/"contacts"/p.name).read_text())
    s=g["decisions"][r["tick"]]["state"]
    for obs,a,c in zip(baseline["opts"],r["arms"],contact["options"],strict=True):
        rank=[n for _,n,_ in ranked_receivers(s,a["aim"],6,54.4*POWER[a["kick"]]) if n!=a["shirt"]]
        obs.update(kick=a["kick"],alternate=c["outcome"]=="different teammate",
            rank_actual=rank.index(c["actual"]) if c["outcome"]=="different teammate" else None,
            alternate_cells=[levels(*projected(s,"ours",n,6),family(s["ours_roles"][n]),n) for n in rank])
    return baseline


def cases(groups):
    jobs=[(group,p,TABLE if group==NEW else MATCHED) for group in groups for p in fixtures(group)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        return list(pool.map(record,jobs))


def train():
    data=cases(HISTORY)
    opts=[o for r in data for o in r["opts"] if o["category"]=="other"]
    alt=fit(np.array([o["vector"] for o in opts]),np.array([o["alternate"] for o in opts],dtype=float))
    freq={k:np.zeros(10,dtype=float) for k in ("all","h","l","p")}
    failures=defaultdict(lambda:[0,0])
    for o in opts:
        if o["alternate"]:
            for k in ("all",o["kick"]):
                freq[k][o["rank_actual"]]+=1
        else:
            gf,ga=o["thirty"]
            accumulate(failures,["unknown",o["origin"]],gf-ga)
    parent=(freq["all"]+1)/(sum(freq["all"])+len(freq["all"]))
    model=dict(alternate=alt,training_other=len(opts),training_alternates=int(freq["all"].sum()),
               frequency={k:((freq[k]+12*parent)/(freq[k].sum()+12)).tolist() for k in ("p","l","h")},
               residual=failures)
    frozen_json(OUT/"model.json",model)


def evaluate(data,group):
    base=json.loads((BASE/"model.json").read_text())
    model=json.loads((OUT/"model.json").read_text())
    hist={k:[] for k in ("nearest","single","multiple")}
    preds=[]; truth=[]; alternate_correct=0
    feature_counts=[]
    for r in data:
        opts=r["opts"]
        p=probabilities(opts,base["completion"],base["interception_after_failed_target"])
        q=1/(1+np.exp(-scores(np.array([o["vector"] for o in opts]),model["alternate"])))
        values={k:[] for k in hist}
        for i,o in enumerate(opts):
            mass=p[i,2]*q[i]
            preds.append(mass)
            truth.append(int(o["alternate"]))
            v=averaged(base["receipt_cells"],o["cells"])
            opponent=averaged(base["other_returns"],["intercept","intercept/"+o["origin"]])
            rest=averaged(base["other_returns"],["other","other/"+o["origin"]])
            w=np.array(model["frequency"][o["kick"]][:len(o["alternate_cells"])])
            w=w/w.sum()
            other_value=sum(share*averaged(base["receipt_cells"],keys) for share,keys in zip(w,o["alternate_cells"],strict=True))
            residual=averaged(model["residual"],["unknown",o["origin"]])
            values["nearest"].append(0.)
            values["single"].append(float(p[i]@[v,opponent,rest]))
            values["multiple"].append(float(p[i]@[v,opponent,q[i]*other_value+(1-q[i])*residual]))
            if o["alternate"]:
                alternate_correct+=np.argmax(w)==o["rank_actual"]
        feature_counts.append(int(np.argmax(values["single"])!=np.argmax(values["multiple"])))
        for mode in hist:
            j=int(np.argmax(values[mode]))
            pair=r["pair"] if values[mode][r["pair"]]>values[mode][0] else 0
            hist[mode].append(dict(goals=opts[j]["thirty"],final=opts[pair]["final"],j=j))
    results={}
    for mode,rows in hist.items():
        res={}
        for field in ("goals","final"):
            gs=np.array([r[field] for r in rows])
            item=dict(totals=gs.sum(axis=0).tolist())
            for ref in ("nearest","single"):
                d=gs-np.array([r[field] for r in hist[ref]])
                item["over_"+ref]=effect(d[:,0]-d[:,1])
            res[field]=item
        results[mode]=res
    y,p=np.array(truth),np.array(preds)
    mean=model["training_alternates"]/600
    summary=dict(positions=len(data),attempts=len(y),actual_other=int(y.sum()),mean_other_chance=float(p.mean()),
                 brier=float(np.mean((p-y)**2)),constant_brier=float(np.mean((mean-y)**2)),
                 correct_top_alternate=int(alternate_correct),changed_vs_single=sum(feature_counts),scores=results)
    res=results["multiple"]["goals"]
    summary["passed"]=all(res["over_"+ref]["interval"][0]>0 and res["totals"][1]<=results[ref]["goals"]["totals"][1] for ref in ("nearest","single"))
    save(OUT/(group+".json"),summary)
    print(group,len(data),summary["actual_other"],{k:v["goals"]["totals"] for k,v in results.items()},summary["passed"],flush=True)


if __name__=="__main__":
    design()
    if sys.argv[1]=="train":
        train()
        evaluate(cases(TEST),"archived")
    else:
        assert (FRESH/"result.json").exists()
        with ProcessPoolExecutor(max_workers=2) as pool:
            data=list(pool.map(record,[(group,p,FRESH) for group,ps in sources().items() for p in ps]))
        evaluate(data,"prospective")
