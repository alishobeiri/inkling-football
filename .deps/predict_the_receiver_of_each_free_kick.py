"""Learn which teammate each delivery actually targets from observations at the restart request."""
from math import dist,hypot
from pathlib import Path
from time import sleep

import numpy as np

from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from learn_own_free_kick_value import CHAMPION,FRESH,PASS
from match_store import load_match,save
from onside_passing import POWER
from passing_targets import held_key
from probe_own_half_free_kicks import OUT as HISTORICAL
from replay_the_ground_restart import OUT as CURRENT
from short_pass_projection import UNIT,ranked_receivers
from shot_preparation import metres
from trace_the_sprint_players_matches import OUT as TRACES,load


OUT=CURRENT/"receiver-at-contact"
BUTTONS={"p":4,"l":5,"h":6}
RIDGE=.012


def geometry(s):
    ball=metres(s["ball"])
    aim=held_key(s)
    ux,uy=UNIT.get(aim,(0.,0.))
    face=1 if ball[1]>=0 else -1
    taker=metres(s["ours"][s["active"]])
    opponents=[metres(p) for j,p in enumerate(s["theirs"]) if s["theirs_active"][j]]
    x=[]
    for j,p in enumerate(s["ours"]):
        px,py=metres(p)
        dx,dy=px-ball[0],py-ball[1]
        length=max(.1,hypot(dx,dy))
        room=min(dist((px,py),o) for o in opponents)
        aim_cos=(dx*ux+dy*uy)/length
        forward=dx/length
        across=dy*face/length
        taker_dx,taker_dy=ball[0]-taker[0],(ball[1]-taker[1])*face
        # Include direction and distance separately since a nearby and a distant player can share a bearing.
        x.append([dx/25,abs(dy)/20,dy*face/20,length/25,(length/25)**2,forward,across,aim_cos,
                  float(j==0),min(20,room)/10,abs(py)/25,forward*abs(ball[1])/25,forward*ball[0]/40,
                  forward*ux,across*uy*face,forward*taker_dx,across*taker_dy,
                  *[hypot(dx-v,dy)/25 for v in (6,13,22,38)],
                  *[hypot(dx-v*ux,dy-v*uy)/25 for v in (8,18,32)],
                  *[hypot(dx-v,dy*face+y)/25 for v,y in ((7,8),(12,14),(20,12))]])
    mask=[bool(on and j!=s["active"]) for j,on in enumerate(s["ours_active"])]
    return np.asarray(x),np.asarray(mask)


def probs(x,mask,w):
    scores=np.where(mask,x@w,-1e6)
    p=np.exp(scores-np.max(scores,axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)


def fit(rows,k):
    x=np.array([r["x"] for r in rows])
    mask=np.array([r["mask"] for r in rows])
    target=np.array([r["targets"][k] for r in rows])
    check(mask[np.arange(len(rows)),target].all(),"Observed receiver was unavailable")
    scale=np.maximum(.1,x[mask].std(axis=0))
    x=x/scale
    # Match-level weighting prevents frequently awarded free kicks from dominating the fit.
    seeds=np.array([r["seed"] for r in rows])
    weight=np.array([1/sum(seeds==i) for i in seeds])
    weight/=weight.sum()
    w=np.zeros(x.shape[-1])
    def loss(a):
        p=probs(x,mask,a)
        return -weight@np.log(np.maximum(1e-15,p[np.arange(len(rows)),target]))+.5*RIDGE*(a@a)
    for _ in range(60):
        p=probs(x,mask,w)
        mean=np.einsum("ij,ijk->ik",p,x)
        grad=weight@(mean-x[np.arange(len(rows)),target])+RIDGE*w
        if np.max(np.abs(grad))<1e-6:
            break
        centred=x-mean[:,None,:]
        flat=(centred*np.sqrt(p*weight[:,None])[:,:,None]).reshape(-1,x.shape[-1])
        step=np.linalg.solve(flat.T@flat+RIDGE*np.eye(len(w)),grad)
        current=loss(w)
        for divisor in (1,2,4,8,16,32,64):
            proposed=w-step/divisor
            if loss(proposed)<current:
                w=proposed
                break
        else:
            break
    return (w/scale).tolist()


def record(seed,t,s,targets):
    x,mask=geometry(s)
    aim=held_key(s) or "6"
    baselines={k:[ranked_receivers(s,head,4,54.4*POWER[k])[0][1] for head in (aim,"6")] for k in targets}
    return dict(seed=seed,tick=t,x=x,mask=mask,targets=targets,baselines=baselines)


def old_paths():
    return dict(screen=sorted(CHAMPION.glob("screen-*/challenger/match-*.json")),
                confirmation=sorted(CHAMPION.glob("confirmation-*/challenger/match-*.json")),
                new_outlet_prompt=sorted(PASS.glob("screen-*/challenger/match-*.json")),
                separate_player_games=sorted(FRESH.glob("screen-*/current/match-*.json")))


def historical(group,paths):
    data=[]
    for p in paths:
        events=read(HISTORICAL/group/p.name)
        if events:
            states=load_match(p)["decisions"]
            for e in events:
                targets={}
                for k,expected in BUTTONS.items():
                    kick=e["arms"][k]["physical_kick"]
                    check(kick and kick[0]==expected and isinstance(kick[1],int),"Ambiguous native target in training archive")
                    targets[k]=kick[1]
                data.append(record(e["seed"],e["tick"],states[e["tick"]]["state"],targets))
    return data


def evaluate(data,weights):
    scores={}
    for k,w in weights.items():
        measured=[r for r in data if k in r["targets"]]
        if not measured:
            continue
        x=np.array([r["x"] for r in measured])
        mask=np.array([r["mask"] for r in measured])
        y=np.array([r["targets"][k] for r in measured])
        p=probs(x,mask,np.asarray(w))
        check(mask[np.arange(len(y)),y].all(),"Invalid target at evaluation")
        top=p.argmax(axis=1)
        confident=p.max(axis=1)>=.6
        baselines=np.array([r["baselines"][k] for r in measured])
        scores[k]=dict(kicks=len(y),top1=int((top==y).sum()),top2=int((np.argsort(p)[:,-2:]==y[:,None]).any(axis=1).sum()),
            held_heading=int((baselines[:,0]==y).sum()),forward_heading=int((baselines[:,1]==y).sum()),
            confident=int(confident.sum()),confident_correct=int(((top==y)&confident).sum()),
            nll=float(-np.log(np.maximum(1e-15,p[np.arange(len(y)),y])).mean()))
    return scores


def main():
    OUT.mkdir(exist_ok=True)
    old=old_paths()
    design=read(HISTORICAL/"value-design.json")
    current=read(TRACES/"design.json")["fixtures"]
    seen=set()
    for g,ps in {**old,**{k:[Path(p) for p in v] for k,v in current.items()}}.items():
        seeds={p.name for p in ps}
        if g in old:
            check(seeds==set(design["fixtures"][g]),"Different historical receiver sample")
        check(len(seeds)==len(ps) and seeds.isdisjoint(seen),"Overlapping receiver evaluation seeds")
        seen.update(seeds)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),ridge=RIDGE,training=["screen","confirmation"],
        validation=["new_outlet_prompt","separate_player_games","public","archived"],
        historical=signature(HISTORICAL/"value-design.json"),sprint=signature(CURRENT/"design.json"),
        method="Fit separately for each physical pass type on two older groups of forty matches. Compare an "
        "eleven-shirt conditional logistic model with the receiver from the held aim and a forward aim. Use "
        "only the request state. Weight each match equally and score the actual engine-selected target at "
        "kick contact. Hold the model fixed for two further older groups and both sprint cohorts. Report "
        "top two accuracy and accuracy when the highest probability is at least 60 percent."))
    train=historical("screen",old["screen"])+historical("confirmation",old["confirmation"])
    w={k:fit(train,k) for k in BUTTONS}
    frozen_json(OUT/"weights.json",w)
    results={}
    for g in ("new_outlet_prompt","separate_player_games"):
        results[g]=evaluate(historical(g,old[g]),w)
    save(OUT/"external-validation.json",results)
    for g,paths in current.items():
        while not all((CURRENT/g/Path(p).name).is_file() for p in paths):
            sleep(5)
        rows=[]
        for path in paths:
            p=Path(path)
            events=read(CURRENT/g/p.name)["events"]
            if events:
                d=load(TRACES/g/(p.stem+".json.gz"))
                for e in events:
                    targets={k:e["arms"][arm]["target"] for k,arm in (("h","usual"),("p","ground"))
                             if e["arms"][arm]["kick"]==BUTTONS[k] and e["arms"][arm]["target"] is not None}
                    rows.append(record(d["seed"],e["tick"],d["states"][e["tick"]],targets))
        results[g]=evaluate(rows,w)
        save(OUT/(g+"-result.json"),results[g])
        print(g,results[g],flush=True)


if __name__=="__main__":
    main()
