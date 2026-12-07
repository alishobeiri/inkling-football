"""Learn 30-second passing value from the first two seconds and independently fitted continuation values."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from match_store import load_match,save
from receipt_field_value import features as pitch
from value_both_ends_of_an_own_half_pass import OUT as DIRECT,RISK,WINDOW,assess,expected,fit_counts,fixtures,older_games,poisson,vectors


OUT=DIRECT/"two-second-continuation"
FIRST=20
REST=WINDOW-FIRST


def view(s):
    gf,ga=s["score"]
    return pitch(s)+[s["steps_left"]/3000,min(gf,4),min(ga,4),int(gf>ga),int(gf==ga)]


def extract(job):
    group,path=job
    source=DIRECT/group/path.name
    dest=OUT/group/path.with_suffix(".npz").name
    if dest.exists():
        with np.load(dest) as d:
            check(d["source"].item()==signature(source),"Direct pass labels changed")
        return dest
    packet=read(source)
    check(packet["match"]==signature(path),"Different football match for continuation values")
    g=load_match(path);rows=g["decisions"];end=len(rows)
    states=[r["state"] for r in rows]+[g["final_state"]]
    goals=np.array([s["score"] for s in states])
    # Sample ordinary play and every after-pass state. Include exposure shortened by the final whistle.
    all_ticks=sorted(set(range(g["seed"]%20,end,20))|{e["tick"]+FIRST for e in packet["examples"] if e["tick"]+FIRST<end})
    stop=np.minimum(end,np.array(all_ticks)+REST)
    ticks=np.array([e["tick"] for e in packet["examples"]],int)
    mid=np.minimum(ticks+FIRST,end)
    dst=np.minimum(ticks+WINDOW,end)
    data=dict(vx=np.array([view(states[t]) for t in all_ticks]),vy=goals[stop]-goals[all_ticks],
              ve=(stop-all_ticks)/REST,mid=np.array([view(states[t]) for t in mid]),me=(dst-mid)/REST,
              start=np.array([view(states[t]) for t in ticks]),instant=goals[mid]-goals[ticks],returns=goals[dst]-goals[ticks],
              qx=np.array([e["x"] for e in packet["examples"]]),cover=np.array([e["cover"] for e in packet["examples"]]),
              exposure=(dst-ticks)/WINDOW,ticks=ticks,seed=g["seed"],source=signature(source))
    check(data["returns"].tolist()==[e["goals"] for e in packet["examples"]],"Two- and thirty-second clocks disagree")
    with dest.with_suffix(".writing.npz").open("wb") as f:
        np.savez_compressed(f,**data)
    dest.with_suffix(".writing.npz").replace(dest)
    return dest


def get_sets():
    cur=fixtures();old=older_games()
    groups=dict(train=old["train"],tune=old["tune"],earlier=old["held"],public=cur["public"],archived=cur["archived"])
    check(len({p.name for ps in groups.values() for p in ps})==340,"Game folds overlap")
    result={}
    for group,paths in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            files=list(pool.map(extract,[(group,p) for p in paths]))
        by_match=[]
        for f in files:
            with np.load(f) as a:
                by_match.append({k:a[k] for k in a.files if k!="source"})
        result[group]=by_match
    return result


def concat(games,key):
    return np.concatenate([g[key] for g in games if len(g[key])],axis=0)


def head_pair(x,y,exposure,reg):
    return [fit_counts(x,y[:,j],exposure,reg) for j in range(2)]


def predict_pair(x,heads,exposure):
    return np.stack([expected(x,h,exposure) for h in heads],axis=1)


def field_model(games):
    return head_pair(concat(games,"vx"),concat(games,"vy"),concat(games,"ve"),120)


def prepass(games,risk):
    original=vectors(concat(games,"qx"),concat(games,"cover"),risk)["both_ends"]
    return np.column_stack((original,concat(games,"start")))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(DIRECT/"design.json"),
        method="Train a value function for goals scored and conceded in the next 28 seconds on Hard states "
        "sampled across the entire pitch. Split the 120 training games into five full-match folds. For each "
        "training pass, combine the actual first two seconds with the expected return from its new pitch "
        "position under a value function trained on the other four folds. Fit a pre-button pass-value model "
        "to a blend of this target and actual 30-second goals. Choose blend and regularization on 40 tuning "
        "games, separately for each end. Validate on 80+40+60 independent games using actual 30-second goals. "
        "Require lower net-goal MSE in all three groups than direct return fitting on identical variables "
        "and the original field, turnover and full-geometry comparators, plus lower pooled per-side goal "
        "likelihood loss than each. No trajectory after the proposed button enters the decision features."))
    groups=get_sets()
    train=groups["train"];tune=groups["tune"]
    order=np.random.default_rng(39430).permutation(len(train))
    folds=[set(map(int,chunk)) for chunk in np.array_split(order,5)]
    check(set.union(*folds)==set(range(120)) and sum(map(len,folds))==120,"Incomplete cross-fitting folds")
    for fold in folds:
        v=field_model([g for i,g in enumerate(train) if i not in fold])
        for i in fold:
            g=train[i]
            if len(g["ticks"]):
                g["future"]=predict_pair(g["mid"],v,g["me"])
            else:
                g["future"]=np.empty((0,2))
    risk=read(RISK/"estimates.json")["passing"]
    x=prepass(train,risk);y=concat(train,"returns");w=concat(train,"exposure")
    smoothed=concat(train,"instant")+concat(train,"future")
    xt=prepass(tune,risk);yt=concat(tune,"returns");wt=concat(tune,"exposure")
    selected={}
    for kind,blends in (("direct",(0.,)),("continuation",(.35,.7,1.))):
        heads=[]
        for j in range(2):
            candidates=[]
            for mix in blends:
                label=(1-mix)*y[:,j]+mix*smoothed[:,j]
                for penalty in (40,160,640):
                    h=fit_counts(x,label,w,penalty)
                    error=poisson(expected(xt,h,wt),yt[:,j]).mean()
                    candidates.append((error,dict(h,mix=mix)))
            heads.append(min(candidates,key=lambda item:item[0])[1])
        selected[kind]=heads
    v=field_model(train)
    frozen_json(OUT/"models.json",dict(heads=selected,after_two_seconds=v))
    reports=[]
    for name in ("tune","earlier","public","archived"):
        gs=groups[name];q=prepass(gs,risk);truth=concat(gs,"returns");exposure=concat(gs,"exposure")
        base=read(DIRECT/(name+"-report.json"))["scores"]
        score=dict(base)
        score.update({k:assess(predict_pair(q,h,exposure),truth) for k,h in selected.items()})
        field=assess(predict_pair(concat(gs,"mid"),v,concat(gs,"me")),truth-concat(gs,"instant"))
        report=dict(requests=len(q),matches=len(gs),actual_28s_after_touch=field,scores=score)
        save(OUT/(name+"-report.json"),report)
        print(name,len(q),{k:round(a["net_mse"],6) for k,a in score.items()},flush=True)
        if name!="tune":
            reports.append(report)
    def aggregate(k):
        return sum(r["requests"]*np.array(r["scores"][k]["poisson"]) for r in reports)/sum(r["requests"] for r in reports)
    comparators=("direct","both_ends","turnover","field")
    valid=all(all(r["scores"]["continuation"]["net_mse"]<r["scores"][k]["net_mse"] for r in reports)
              and np.all(aggregate("continuation")<aggregate(k)) for k in comparators)
    save(OUT/"decision.json",dict(test_paired_actions=bool(valid),blends=[h["mix"] for h in selected["continuation"]],
                                  likelihood={k:aggregate(k).tolist() for k in (*comparators,"continuation")}))


if __name__=="__main__":
    main()
