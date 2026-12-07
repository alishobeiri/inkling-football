"""Let Inkling choose pass length with scores learned from three matched native continuations."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import sys

import numpy as np

from audit_pre_receipt_motion import groups
from collect_forward_pass_returns import OUT as EXTRA
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from learn_pass_value_from_matches import LABELS,UTILITY
from match_store import load_match,save
from pass_release_routes import route
from passing_targets import held_key
from play_crowded_warning import read
from probe_pass_length_on_hard import OUT as TRIPLES
from rank_passes_at_full_time import coordinates
from sampling_protocol import MENU_SUFFIX

OUT=TRIPLES/"learned-ranking"
BUTTONS=("6","h","l")
SYSTEM=("You control @. Attack right and keep our own goal safe. Read the carry and the two forward passes. "
        "A receiver and available space are estimates. Choose one native button."+MENU_SUFFIX)


def observations(group):
    gs=groups();extra=read(EXTRA/"design.json");result=[]
    if group=="held":parts=[("second",None)]
    elif group=="replication":parts=[("random",extra["holdout"])]
    else:parts=[("screen" if group=="train" else "first",None),("random",extra[group])]
    for phase,limit in parts:
        cases={}
        for r in read(TRIPLES/(phase+"-choices.json")):cases.setdefault(r["seed"],[]).append(r)
        for p in gs[phase]:
            seed=int(p.stem[6:])
            if seed not in cases or (limit is not None and p.name not in limit):continue
            trace=load_match(p)["decisions"]
            for r in cases[seed]:
                t=r["tick"];s=trace[t]["state"];head=held_key(s);a,b=(route(s,head,k) for k in ("h","l"))
                assert a and b and not a["offside"] and not b["offside"]
                x=coordinates(trace,t)+[b["gain"],b["room"],b["lane"],float(a["shirt"]==b["shirt"])]
                y=np.array([[int(r["arms"][k][m]) for m in LABELS] for k in BUTTONS])
                result.append(dict(seed=seed,tick=t,x=x,y=y.tolist(),shirt=s["active"],time=int(90*t/3000),
                    score=s["score"],targets={k:{v:z[v] for v in ("gain","room","lane")} for k,z in (("h",a),("l",b))}))
    return result


def fit(rows,reg):
    x=np.array([r["x"] for r in rows]);y=np.array([r["y"] for r in rows]);y=(y[:,1:]-y[:,:1])@UTILITY
    freq=Counter(r["seed"] for r in rows);w=np.array([1/freq[r["seed"]] for r in rows]);w*=len(w)/w.sum()
    mean=np.average(x,axis=0,weights=w);scale=np.maximum(np.sqrt(np.average((x-mean)**2,axis=0,weights=w)),.15)
    z=np.clip((x-mean)/scale,-3,3);bias=np.average(y,axis=0,weights=w)
    weights=np.linalg.solve((z.T*w)@z+reg*np.eye(z.shape[1]),(z.T*w)@(y-bias))
    return dict(mean=mean.tolist(),scale=scale.tolist(),bias=bias.tolist(),weights=weights.tolist())


def estimates(row,head):
    z=np.clip((row["x"]-np.array(head["mean"]))/head["scale"],-3,3)
    return np.r_[0.,z@head["weights"]+head["bias"]]


def score(rows,picks):
    deltas=[np.array(r["y"][k])-r["y"][0] for r,k in zip(rows,picks,strict=True)]
    d=np.sum(deltas,axis=0);freq=Counter(r["seed"] for r in rows)
    return dict(n=len(rows),use=Counter(BUTTONS[k] for k in picks),fixtures=len(freq),delta=dict(zip(LABELS,d.tolist())),
        weighted_return=float(sum(float(v@UTILITY)/freq[r["seed"]] for r,v in zip(rows,deltas,strict=True))/len(freq)),
        passed=bool(sum(k!=0 for k in picks)>=5 and d[1]<=0 and d[0]-d[1]>=0 and d[2]<=0 and (d[1]<0 or d[0]-d[1]>0)))


def menu(r,val=None,margin=0.):
    lines=["6=carry forward"]
    for k,name in (("h","high pass"),("l","long pass")):
        a=r["targets"][k]
        lines.append(f"{k}={name}: possible onside outlet {a['gain']:.0f} m ahead, {a['room']:.1f} m of room, {a['lane']:.1f} m of route clearance")
    if val is not None:
        for j in range(1,3):lines[j]+=f", estimated return versus carry {val[j]:+.1f}"
    index=(r["tick"]+r["shirt"])%3;lines=lines[index:]+lines[:index]
    return (f"Minute {r['time']}, score {r['score'][0]}-{r['score'][1]}. @ #{r['shirt']} in our half. Nearest opponent {r['x'][5]:.1f} m. "
            +(f"Returns weight goals for, goals against and early turnover risk. A difference within {margin:.2f} is treated as close. " if val is not None else "")+" | ".join(lines))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(system=SYSTEM,method="Compare three native buttons in the same states. Fit paired incremental returns for the long and high passes relative to the carry: 30-second GF minus 1.5 GA, minus 0.20 per five-second home loss plus 0.15 per controlled eight-metre advance. Give each fixture equal weight. Train on reference-screen and 30 preallocated no-teacher fixtures; tune ridge 10/40/120 and carry margins 0/0.15/0.30 on reference-first and 10 other fixtures. Compare actual one-token Inkling replies to geometry alone and geometry with learned return on the separate no-teacher 40 and 20 fixtures. Require five changes, no extra goals conceded or turnovers, no lower net goals, and a strict net-goal or concession improvement on both before full matches."))
    if "--design" in sys.argv:return
    data={}
    for g in ("train","tune","held","replication"):
        f=OUT/(g+"-examples.json")
        if not f.is_file():save(f,observations(g))
        data[g]=read(f)
    choices=[]
    for reg in (10,40,120):
        h=fit(data["train"],reg)
        for margin in (0,.15,.30):
            def pick(r):
                a=estimates(r,h);a[0]+=margin;return int(np.argmax(a))
            s=score(data["tune"],[pick(r) for r in data["tune"]])
            choices.append((s["passed"],s["weighted_return"],reg,margin,h))
    ok,_,reg,margin,h=max(choices,key=lambda v:v[:4])
    frozen_json(OUT/"model.json",dict(head=h,reg=reg,margin=margin,tune_passed=ok))
    if "--fit-only" in sys.argv:return
    p=groups()["second"][0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        for group in ("held","replication"):
            rs=data[group];report={};actions={}
            for variant in ("geometry","learned"):
                def ask(r):
                    v=estimates(r,h)
                    text=menu(r,v if variant=="learned" else None,margin)
                    return BUTTONS.index(cache.choose(text,SYSTEM))
                with ThreadPoolExecutor(6) as pool:picks=list(pool.map(ask,rs))
                actions[variant]=picks
                report[variant]=score(rs,picks)
                save(OUT/(group+"-"+variant+"-replies.json"),[dict(seed=r["seed"],tick=r["tick"],key=BUTTONS[k]) for r,k in zip(rs,picks)])
            changed=sum(x!=y for x,y in zip(actions["geometry"],actions["learned"],strict=True))
            a,b=[report[k]["delta"] for k in ("geometry","learned")]
            delta={k:b[k]-a[k] for k in a}
            passed=bool(report["learned"]["passed"] and changed>=5 and delta["ga"]<=0 and delta["own_half_loss"]<=0
                        and delta["gf"]-delta["ga"]>=0 and (delta["ga"]<0 or delta["gf"]-delta["ga"]>0))
            report.update(changed=changed,relative_to_geometry=delta,passed=passed)
            save(OUT/(group+".json"),report);print(group,report,flush=True)
    finally:cache.db.close()


if __name__=="__main__":main()
