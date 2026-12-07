"""Estimate the actual pass target, first touch and interception risk from observations at the button press."""
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

import numpy as np

from check_pass_before_challenge import fresh,training_paths
from compare_clean_defenses import frozen_json
from hard_evals import TRIALS,check,read,signature
from match_store import load_match,save
from offside_attempt import initial_request
from onside_passing import margin
from pass_recipient_forecast import inputs
from passing_targets import held_key
from replay_box_entry_choices import fixtures
from short_pass_projection import projected
from shot_preparation import M,metres
from wing_outlet_context import clearance


OUT=TRIALS/"physical-short-pass-outcomes-v1"
OPPONENT,NO_KICK,NO_RECEIPT=11,12,13


def context(rows,t):
    s=rows[t]["state"]
    n=s["active"]
    heading=held_key(s)
    vectors,mask=inputs(s,"p")
    b=metres(s["ball"])
    opponents=[projected(s,"theirs",j,4) for j,on in enumerate(s["theirs_active"]) if on]
    for j,v in enumerate(vectors):
        target=projected(s,"ours",j,4)
        v.extend([clearance(b,target,opponents)/6,margin(s,j)/15,dist(target,(M,0))/50])
    facing_age=0
    for i in range(t-1,max(-1,t-9),-1):
        z=rows[i]["state"]
        if z["active"]!=n or z["mode"]!="normal" or held_key(z)!=heading:
            break
        facing_age+=1
    vx,vy=metres(s["ours_direction"][n])
    near=min(dist(b,p) for p in opponents)
    common=[b[0]/M,abs(b[1])/34,vx,vy*(1 if b[1]>=0 else -1),near/5,
            facing_age/8,"sprint" in s["sticky"],"dribble" in s["sticky"],n<=4,5<=n<=8,
            s["steps_left"]/3000,np.clip(s["score"][0]-s["score"][1],-3,3)/3]
    nominal=min((v[0],j) for j,v in enumerate(vectors) if mask[j])[1]
    return vectors,mask,common,nominal


def sample(job):
    path,cache=job
    game=load_match(path)
    records=read(cache/path.name)
    check(records["seed"]==game["seed"] and records["score"]==game["score"],"Different contact log")
    touches=records["touches"]
    times=[e["tick"] for e in touches]
    rows=game["decisions"]
    data=[]
    for i,r in enumerate(rows[:-56]):
        s=r["state"]
        n=s["active"]
        if not n or r["reply"]!="p" or not held_key(s) or not initial_request(rows,i):
            continue
        kick=None
        for j in range(bisect_left(times,i),bisect_left(times,i+15)):
            e=touches[j]
            if (e["team"],e["shirt"])!=(0,n) or any(z["state"]["mode"]!="normal" or z["state"]["score"]!=s["score"] for z in rows[i:e["tick"]+1]):
                break
            if e["type"]=="kicked" and e["action"] in ("short pass","long pass","high pass","header","shot"):
                if e["action"]=="short pass":
                    kick=j
                break
        outcome,target=NO_KICK,-1
        if kick is not None:
            e=touches[kick]
            target=e["targets"][-1] if e.get("targets") else -1
            outcome=NO_RECEIPT
            for other in touches[kick+1:bisect_left(times,e["tick"]+40)]:
                if any(z["state"]["mode"]!="normal" or z["state"]["score"]!=s["score"] for z in rows[e["tick"]:other["tick"]+1]):
                    break
                if (other["team"],other["shirt"])!=(0,n):
                    outcome=OPPONENT if other["team"] else other["shirt"]
                    break
        x,m,common,nominal=context(rows,i)
        check(outcome>=11 or m[outcome],"Inactive receiver in historical event")
        if target>=0 and not m[target]:
            target=-1
        bx,by=metres(s["ball"])
        data.append((x,m,common,nominal,outcome,target,bx>=5 and abs(by)>=10))
    return data


def stats(y,target,nom,mask,touch,native,prior):
    idx=np.flatnonzero(mask)
    received=idx[y[idx]<11]
    released=idx[target[idx]>=0]
    return dict(requests=len(idx),physical_kicks=int(np.sum(y[idx]!=NO_KICK)),observed_targets=len(released),
        learned_targets=int(np.sum(native[released].argmax(1)==target[released])),
        heading_targets=int(np.sum(nom[released]==target[released])),team_first=len(received),
        learned_receivers=int(np.sum(touch[received,:11].argmax(1)==y[received])),
        heading_receivers=int(np.sum(nom[received]==y[received])),opponent_first=int(np.sum(y[idx]==OPPONENT)),
        risk_brier=float(np.mean((touch[idx,OPPONENT]-(y[idx]==OPPONENT))**2)),
        prior_brier=float(np.mean((prior-(y[idx]==OPPONENT))**2)))


def main():
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(581)
    groups=dict(train=training_paths()[:60],tune=training_paths()[60:],first=fresh("first"),second=fresh("second"))
    seeds=[int(p.stem[6:]) for paths in groups.values() for p,c in paths]
    excluded={int(p.stem[6:]) for g,paths in fixtures().items() if g in ("public","archived") for p in paths}
    check(len(seeds)==len(set(seeds))==160 and not excluded.intersection(seeds),"Short-pass evaluation overlap")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),fixtures={g:[p.name for p,c in ps] for g,ps in groups.items()},
        method="Fit on 60 earlier Hard fixtures with replay-observed pass targets and touches. Tune on 20 and "
        "test on two independent groups of 40, all disjoint from the wing experiments. At the first short-pass "
        "request, predict the receiving teammate, an opponent touching first, no actual short kick, or a kick "
        "without an observed recipient. Separately predict the simulator's actual selected shirt on a physical "
        "kick. Measure the attack-wing subset separately. Require better top-shirt accuracy at release and "
        "first touch and lower interception Brier than a constant trained on earlier wing passes in each test group."))
    sets={}
    with ProcessPoolExecutor(3) as pool:
        for group,ps in groups.items():
            dest=OUT/(group+"-requests.npz")
            if not dest.is_file():
                data=[r for batch in pool.map(sample,ps) for r in batch]
                columns=dict(zip(("x","mask","common","nom","y","target","wide"),map(np.asarray,zip(*data)),strict=True))
                np.savez_compressed(dest,**columns)
            with np.load(dest) as d:
                sets[group]={k:d[k] for k in d.files}
    training=sets["train"]
    valid=training["x"][training["mask"]]
    mean=valid.mean(0);scale=valid.std(0).clip(.05)
    common_mean=training["common"].mean(0);common_scale=training["common"].std(0).clip(.05)
    for d in sets.values():
        d["input"]=torch.as_tensor(((d["x"]-mean)/scale).clip(-6,6),dtype=torch.float32)
        d["shared"]=torch.as_tensor(((d["common"]-common_mean)/common_scale).clip(-6,6),dtype=torch.float32)
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.runner=nn.Sequential(nn.Linear(len(mean)+len(common_mean),48),nn.ReLU(),nn.Linear(48,24),nn.ReLU())
            self.touch=nn.Linear(24,1)
            self.target=nn.Linear(24,1)
            self.other=nn.Sequential(nn.Linear(24+len(common_mean),24),nn.ReLU(),nn.Linear(24,3))
        def forward(self,x,common,mask):
            runner=self.runner(torch.cat((x,common[:,None,:].expand(-1,11,-1)),2))
            maximum=runner.masked_fill(~mask[:,:,None],-1e4).max(dim=1).values
            touch=self.touch(runner).squeeze(-1).masked_fill(~mask,-1e4)
            target=self.target(runner).squeeze(-1).masked_fill(~mask,-1e4)
            return torch.cat((touch,self.other(torch.cat((maximum,common),1))),1),target
    net=Model()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001)
    def logits(d,idx):
        return net(d["input"][idx],d["shared"][idx],torch.as_tensor(d["mask"])[idx])
    def loss(d,idx):
        touch,target=logits(d,idx)
        y=torch.as_tensor(d["y"])[idx]
        labels=torch.as_tensor(d["target"])[idx]
        return nn.functional.cross_entropy(touch,y)+.6*nn.functional.cross_entropy(target,labels,ignore_index=-1)
    best=float("inf")
    for epoch in range(30):
        for idx in torch.randperm(len(training["y"])).split(128):
            optimizer.zero_grad(); loss(training,idx).backward(); optimizer.step()
        with torch.no_grad():
            tune=sets["tune"]
            ix=np.flatnonzero(tune["wide"])
            score=loss(tune,ix).item()
            if score<best:
                best=score
                state={k:v.detach().clone() for k,v in net.state_dict().items()}
                best_epoch=epoch+1
    net.load_state_dict(state)
    np.savez_compressed(OUT/"receiver-estimates.npz",mean=mean,scale=scale,common_mean=common_mean,
                        common_scale=common_scale,**{k:v.numpy() for k,v in state.items()})
    reports={}
    for g,d in sets.items():
        with torch.no_grad():
            tp,npred=[v.softmax(1).numpy() for v in logits(d,slice(None))]
        reports[g]={}
        for phase in ("all","wing"):
            mask=d["wide"] if phase=="wing" else np.ones(len(tp),bool)
            train_mask=training["wide"] if phase=="wing" else np.ones(len(training["y"]),bool)
            prior=float(np.mean(training["y"][train_mask]==OPPONENT))
            reports[g][phase]=stats(d["y"],d["target"],d["nom"],mask,tp,npred,prior)
    accepted=all(r["learned_targets"]>r["heading_targets"] and r["learned_receivers"]>r["heading_receivers"]
                 and r["risk_brier"]<r["prior_brier"] for r in (reports[g]["wing"] for g in ("first","second")))
    save(OUT/"result.json",dict(epoch=best_epoch,groups=reports,advance=accepted))
    print("Independent wing requests",{g:reports[g]["wing"] for g in ("first","second")},accepted,flush=True)


if __name__=="__main__":
    main()
