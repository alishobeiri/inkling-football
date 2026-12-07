"""Learn who receives a short pass, including a separate outcome for no teammate reception."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit_turnover_steps import ROOT
from match_store import load_match, save
from opponent_receiver import probabilities
from passing_targets import held_key
from short_pass_receiver import NO_COMPLETION, encode
from switch_play import briefing

PROJECT=ROOT/"runs/tinker-imitation/concession-risk"
WING=PROJECT/"switch-of-play"
OUT=WING/"receiver-forecast"


def sample(path):
    game=load_match(path)
    rows=game["decisions"]
    samples=[]
    last=-1
    for i,row in enumerate(rows[:-40]):
        s=row["state"]
        if i<last or row["reply"]!="p" or s["mode"]!="normal" or s["possession"]!=[0,s["active"]] or not held_key(s):
            continue
        label=NO_COMPLETION
        for j in range(i+1,i+41):
            z=rows[j]["state"]
            if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"][0]==1:
                break
            if z["possession"][0]==0 and z["possession"][1]!=s["active"]:
                label=z["possession"][1]
                break
        last=j
        x,mask,nominal=encode(rows,i)
        if not mask[label]:
            raise ValueError("A shirt unavailable before the pass received it")
        offered=False
        if "switch_play" in game["features"]:
            cue=briefing(game,i)
            offered=bool(cue and "p" in cue[1])
        samples.append((x,mask,label,nominal,offered))
    return samples


def report(data,model,prior):
    x,mask,y,nominal,wing=data
    p=probabilities(x,mask,model)
    team=p[:,:NO_COMPLETION].argmax(-1)
    completed=y!=NO_COMPLETION
    safe=1-p[:,NO_COMPLETION]
    groups={}
    for k,select in (("all",np.ones(len(y),bool)),("wing",wing),("wing_low",wing&(safe<.35)),
                     ("wing_high",wing&(safe>=.60))):
        yes=select&completed
        groups[k]=dict(n=int(select.sum()),completed=int(yes.sum()),identified=int((yes&(team==y)).sum()),
                       nominal=int((yes&(nominal==y)).sum()),brier=float(np.mean((safe[select]-completed[select])**2)) if select.any() else None,
                       prior_brier=float(np.mean((prior-completed[select])**2)) if select.any() else None)
    return groups


def main():
    import torch
    from torch import nn
    torch.manual_seed(93482)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    train=[]
    for sub in ("central-break/confirmation/usual","contested-regain/development/original",
                "shared-marking/confirmation/original","long-free-kick/confirmation/meet",
                "defensive-offside-line/development/original","switch-of-play/development/inside"):
        train.extend(sorted((PROJECT/sub).glob("match-*.json")))
    confirm=sorted((WING/"confirmation/inside").glob("match-*.json"))
    fresh=ROOT/"runs/staged-reliability/medium/20261202T123734152293Z"
    groups=dict(train=train,tune=confirm[:15],test=confirm[15:],fresh_replay=sorted(fresh.glob("match-*.json")))
    assert len(set(p.name for files in groups.values() for p in files))==sum(map(len,groups.values()))
    save(OUT/"design.json",dict(games={k:[int(p.stem.split("-")[-1]) for p in files] for k,files in groups.items()},
         label="First other teammate with possession in the next 40 ticks before an opponent, goal or restart; "
         "otherwise no completion. Features stop at the button observation. Training and evaluation are split by full match."))
    data={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k,files in groups.items():
            rows=[case for batch in pool.map(sample,files) for case in batch]
            data[k]=tuple(np.stack(col) for col in zip(*rows))
            print(k,len(files),len(rows),flush=True)
    xt,mt,yt,_,_=data["train"]
    mean=xt[mt].mean(0)
    scale=np.maximum(.05,xt[mt].std(0))
    def batch(k):
        x,mask,y,*_=data[k]
        return torch.from_numpy(np.clip((x-mean)/scale,-8,8)),torch.from_numpy(mask),torch.from_numpy(y)
    x,mask,y=batch("train")
    vx,vm,vy=batch("tune")
    net=nn.Sequential(nn.Linear(x.shape[-1],48),nn.ReLU(),nn.Linear(48,32),nn.ReLU(),nn.Linear(32,1))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0015)
    best=float("inf")
    target=OUT/"short-pass.npz"
    for epoch in range(32):
        for indices in torch.randperm(len(x)).split(192):
            logits=net(x[indices]).squeeze(-1).masked_fill(~mask[indices],-1e5)
            loss=nn.functional.cross_entropy(logits,y[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val=net(vx).squeeze(-1).masked_fill(~vm,-1e5)
            score=nn.functional.cross_entropy(val,vy).item()
            if score<best:
                best=score
                params=dict(mean=mean,scale=scale)
                for j,layer in enumerate(net[::2]):
                    params[f"w{j}"]=layer.weight.numpy().T.copy()
                    params[f"b{j}"]=layer.bias.numpy().copy()
                assert np.allclose(probabilities(data["tune"][0][:40],data["tune"][1][:40],params),
                                   val[:40].softmax(-1).numpy(),atol=1.e-4)
                np.savez_compressed(target,**params)
    prior=float(np.mean(yt!=NO_COMPLETION))
    with np.load(target,allow_pickle=False) as model:
        checks={k:report(d,model,prior) for k,d in data.items() if k!="train"}
    save(OUT/"performance.json",checks)
    save(OUT/"model.json",dict(path=str(target.relative_to(ROOT)),sha256=sha256(target.read_bytes()).hexdigest()))
    print({k:v["wing"] for k,v in checks.items()},flush=True)


if __name__=="__main__":
    main()
