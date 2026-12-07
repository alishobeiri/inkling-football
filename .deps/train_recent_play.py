"""Fit comparable action rankings with and without recent observed movement and executed controls."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from demonstration_scout import weights
from match_store import save
from player_context import ACTION_KEYS
from recent_play import HISTORY_FIELDS, LAGS, field_input, logits

RUN=ROOT/"runs/tinker-imitation"
OUT=RUN/"concession-risk/recent-play"
REF=ROOT/"runs/training-reference/tamakeri-medium-comparison"
DESIGN=RUN/"spatial-scout/design.json"


def build(x,executed,fields):
    samples=np.arange(len(x))
    movement=x[:,[fields.index(k) for k in HISTORY_FIELDS]]
    pressed=np.eye(len(ACTION_KEYS),dtype=np.float32)[executed]
    parts=[x]
    for lag in LAGS:
        past=np.maximum(0,samples-lag)
        parts.extend((movement[past],pressed[past]*(samples[:,None]>=lag)))
    return np.concatenate(parts,axis=1)


def read_batch(path,teacher_only=False):
    with np.load(path,allow_pickle=False) as batch:
        x=batch["x"];y=batch["y"];fields=batch["fields"].tolist()
        if teacher_only and path.parent.name=="observations":
            ref=json.loads((ROOT/"runs/training-reference/tamakeri-medium"/(path.stem+".json")).read_text())
            np.testing.assert_array_equal(y,ref["actions"])
        executed=y if teacher_only else batch["executed"]
        return build(x,executed,fields),y


def prior():
    cfg=json.loads((RUN/"concession-risk/frozen/features.json").read_text())["demonstration_scout"]
    return weights(cfg["path"],cfg["sha256"])


def load_partition(seeds,source):
    xs=[];ys=[]
    for s in seeds:
        folder=source[str(s)]
        x,y=read_batch(RUN/folder/f"seed-{s}.npz",teacher_only=folder=="observations")
        xs.append(x);ys.append(y)
    return np.concatenate(xs),np.concatenate(ys)


def metrics(z,y,x):
    maximum=z.max(axis=1)
    nll=maximum+np.log(np.exp(z-maximum[:,None]).sum(axis=1))-z[np.arange(len(y)),y]
    subsets={"all":np.ones(len(y),dtype=bool),"own":x[:,0].astype(bool),"opponent":x[:,1].astype(bool),
             "loose":~(x[:,0].astype(bool)|x[:,1].astype(bool))}
    return {k:dict(decisions=int(m.sum()),accuracy=float((z[m].argmax(1)==y[m]).mean()),
                   nll=float(nll[m].mean())) for k,m in subsets.items()}


def save_net(path,net,mean,scale):
    params={"mean":mean,"scale":scale}
    for i,layer in enumerate(net[::2]):
        params[f"w{i}"]=layer.weight.detach().numpy().T.copy()
        params[f"b{i}"]=layer.bias.detach().numpy().copy()
    tmp=path.with_suffix(".partial.npz");np.savez(tmp,**params);tmp.replace(path)
    return params


def fit():
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2)
    design=json.loads(DESIGN.read_text());base=prior();width=len(base["mean"])
    parts=[load_partition(design[k],design["source"]) for k in ("train","tune","test")]
    old=[logits(x[:,:width],base) for x,y in parts]
    report={"seeds":{k:design[k] for k in ("train","tune","test")},"prior":metrics(old[2],parts[2][1],parts[2][0])}
    for name,use_history in (("current",False),("sequence",True)):
        torch.manual_seed(1977)
        xs=[x if use_history else x[:,:width] for x,y in parts]
        mean=xs[0].mean(axis=0);scale=np.maximum(.05,xs[0].std(axis=0))
        inputs=[torch.from_numpy(np.clip((x-mean)/scale,-8,8)) for x in xs]
        previous=list(map(torch.from_numpy,old));labels=[torch.from_numpy(y).long() for x,y in parts]
        net=nn.Sequential(nn.Linear(len(mean),128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),
                          nn.Linear(128,96),nn.ReLU(),nn.Linear(96,len(ACTION_KEYS)))
        nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
        opt=torch.optim.AdamW(net.parameters(),lr=.0008)
        path=OUT/f"{name}.npz";best=float("inf");epochs=[]
        rng=torch.Generator().manual_seed(1977)
        for epoch in range(18):
            for indices in torch.randperm(len(inputs[0]),generator=rng).split(1024):
                resid=net(inputs[0][indices]);z=previous[0][indices]+resid
                loss=F.cross_entropy(z,labels[0][indices])+.003*resid.square().mean()
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                z=previous[1]+net(inputs[1]);loss=float(F.cross_entropy(z,labels[1]));epochs.append(loss)
                if loss<best:
                    best=loss;params=save_net(path,net,mean,scale)
                    np.testing.assert_allclose(logits(xs[1][:128],params),net(inputs[1][:128]).numpy(),atol=2e-5)
        signature=sha256(path.read_bytes()).hexdigest()
        test=old[2]+logits(xs[2],weights(str(path),signature))
        report[name]=metrics(test,parts[2][1],parts[2][0])
        save(OUT/f"{name}.json",dict(path=str(path.relative_to(ROOT)),sha256=signature,history=use_history,
             best_epoch=1+int(np.argmin(epochs)),validation_nll=epochs))
        print(name,report[name]["all"],flush=True)
    save(OUT/"held-out.json",report)


def native_inputs(seed):
    from evaluate_inkling import SCENARIO,simulator_slot
    from football_loop import football,state
    from demonstration_context import measurements
    correction=seed==3225
    if correction:
        path=RUN/f"corrections-two/seed-{seed}.npz"
        x,_=read_batch(path)
        with np.load(path) as data:buttons=data["executed"];score=data["score"]
    else:
        doc=json.loads((REF/f"seed-{seed}.json").read_text())
        buttons=doc["actions"];score=doc["score"]
        path=OUT/"independent"/f"seed-{seed}.npz"
        if path.exists():return
    history=[];xs=[];fields=None
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for tick,k in enumerate(buttons):
                s=state(raw,12,{"demonstration_context":True});rows=history+[dict(state=s)]
                if correction:
                    np.testing.assert_array_equal(field_input(rows,len(history),True),x[tick])
                else:
                    f=measurements(s,history[-4:]);fields=list(f);xs.append(list(f.values()))
                history=(history+[dict(state=s,reply=ACTION_KEYS[k])])[-max(LAGS):]
                obs,_,done,_=env.step(int(k));raw=obs[0];assert done==(tick==3000)
            np.testing.assert_array_equal(raw["score"],score)
        finally:env.close()
    if not correction:
        tmp=path.with_suffix(".partial.npz")
        np.savez_compressed(tmp,x=np.asarray(xs,dtype=np.float32),y=np.asarray(buttons,dtype=np.int8),fields=fields)
        tmp.replace(path)
    else:
        save(OUT/"native-input-check.json",dict(seed=seed,decisions=len(x),identical=True,features=x.shape[1]))


def independent():
    (OUT/"independent").mkdir(exist_ok=True)
    seeds=list(range(8201,8241))
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(native_inputs,seeds))
    batches=[read_batch(OUT/"independent"/f"seed-{s}.npz",teacher_only=True) for s in seeds]
    x,y=map(np.concatenate,zip(*batches))
    base=prior();now=x[:,:len(base["mean"])];old=logits(now,base);results={"prior":metrics(old,y,x)}
    deadline=time.monotonic()+1200
    while not (OUT/"held-out.json").exists():
        if time.monotonic()>deadline:raise TimeoutError("Temporal model training unfinished")
        time.sleep(2)
    for name in ("current","sequence"):
        cfg=json.loads((OUT/f"{name}.json").read_text())
        z=old+logits(x if cfg["history"] else now,weights(cfg["path"],cfg["sha256"]))
        results[name]=metrics(z,y,x)
    save(OUT/"independent.json",dict(seeds=seeds,results=results))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    if "--native" in sys.argv:native_inputs(3225)
    elif "--independent" in sys.argv:independent()
    else:fit()
