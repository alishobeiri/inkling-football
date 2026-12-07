"""Learn short-horizon opponent ball movement from completed full medium games, split by match seed."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import load_match,save
from opponent_forecast import HORIZONS,SCALE,encode,predict
from tactical_context import xy

BASE=ROOT/"runs/tinker-imitation/scout-corrected-goal-search"
OUT=BASE.parent/"opponent-ball-forecast"
TRAIN=list(range(42,70))
VALID=list(range(1701,1721))
POLICIES=[BASE,BASE/"coached-keeper",BASE/"first-touch-wide-clearance",
          BASE.parent/"scout-corrected/all",BASE.parent/"scout-corrected/keeper-outlet"]


def collect(seed):
    path=OUT/f"seed-{seed}.npz"
    if path.exists():return
    xs=[];ys=[];flags=[]
    for d in POLICIES:
        f=d/f"match-{seed}.json"
        if not f.exists():continue
        g=load_match(f)
        assert g["finished"] and g["frames"]==3001
        rows=g["decisions"];by_frame={r["frame"]:r["state"] for r in rows}
        for tick,s in by_frame.items():
            if (tick%3 or tick>2985 or s["mode"]!="normal" or s["possession"][0]==0
                    or s["ball"][0]>.35 or "ours_direction" not in s):
                continue
            # The small horizons use consecutive native observations; truncated traces cannot provide these labels.
            if any(tick+j not in by_frame for j in range(1,15)):
                continue
            x,sign=encode(s);bx,by=xy(s["ball"]);y=[];last=s;active=True
            for j in range(1,15):
                nxt=by_frame[tick+j]
                if nxt["mode"]!="normal" or nxt["score"]!=s["score"]:active=False
                if active:last=nxt
                if j in HORIZONS:
                    fx,fy=xy(last["ball"]);y.extend(((fx-bx)*SCALE,(fy-by)*sign*SCALE))
            xs.append(x);ys.append(y)
            flags.append([s["possession"][0]==1,last["possession"][0]==1 and last["possession"]!=s["possession"],
                          s["ball"][0]<-.62, s["ball"][2]>1])
    if not xs:raise ValueError(f"No eligible observations in development seed {seed}")
    x=np.asarray(xs);y=np.asarray(ys,dtype=np.float32);flags=np.asarray(flags)
    # Policies often share the entire opening of a match. Count identical examples once per seed.
    _,idx=np.unique(np.column_stack((x,y,flags)),axis=0,return_index=True)
    tmp=path.with_suffix(".pending.npz")
    np.savez_compressed(tmp,x=x[idx],y=y[idx],flags=flags[idx]);tmp.replace(path)


def load(seeds):
    rows=[]
    for s in seeds:
        with np.load(OUT/f"seed-{s}.npz") as a:rows.append([a[k] for k in ("x","y","flags")])
    return [np.concatenate(v) for v in zip(*rows)]


def fit():
    import torch
    from torch import nn
    torch.set_num_threads(3);torch.manual_seed(521)
    x,y,f=load(TRAIN);v,t,flags=load(VALID)
    mean=x.mean(0);scale=np.maximum(x.std(0),.05);out_scale=np.maximum(y.std(0),1.)
    def norm(v):return torch.from_numpy(np.clip((v-mean)/scale,-8,8))
    xt=norm(x);vt=norm(v);yt=torch.from_numpy(y/out_scale)
    model=nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,96),nn.ReLU(),
                        nn.Linear(96,64),nn.ReLU(),nn.Linear(64,6))
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    horizon=np.repeat(np.array(HORIZONS,dtype=np.float32),2)
    motion=np.tile(x[:,3:5],(1,3))*horizon
    motionv=np.tile(v[:,3:5],(1,3))*horizon
    def forecast_errors(pred):
        e=np.linalg.norm((pred-t).reshape(len(t),3,2),axis=2)
        return {k:[round(float(a),3) for a in e[mask].mean(0)] for k,mask in
                (("all",np.ones(len(e),bool)),("opponent_owns",flags[:,0]),("loose",~flags[:,0]),
                 ("opponent_new_receiver",flags[:,1]),("near_our_box",flags[:,2]),("aerial",flags[:,3]))}
    # Fit the damping factor using only training games, separately for loose and possessed balls.
    damped=np.empty_like(t)
    for owned in (False,True):
        a=motion[f[:,0]==owned].reshape(-1,3,2);b=y[f[:,0]==owned].reshape(-1,3,2)
        damp=np.sum(a*b,axis=(0,2))/np.maximum(1,np.sum(a*a,axis=(0,2)))
        damped[flags[:,0]==owned]=motionv[flags[:,0]==owned]*damp.repeat(2)
    best=float("inf");path=OUT/"forecast.npz"
    for epoch in range(24):
        for ix in torch.randperm(len(x)).split(512):
            loss=nn.functional.smooth_l1_loss(model(xt[ix]),yt[ix],beta=.45)
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            pred=model(vt).numpy()*out_scale
            err=float(np.linalg.norm((pred-t).reshape(-1,3,2),axis=2).mean())
            if err<best:
                best=err
                params=dict(mean=mean,scale=scale,out_scale=out_scale)
                for i,layer in enumerate(model[::2]):
                    params[f"w{i}"]=layer.weight.detach().numpy().T.copy();params[f"b{i}"]=layer.bias.detach().numpy().copy()
                assert np.allclose(predict(v[:100],params),pred[:100],atol=.0001)
                np.savez_compressed(path,**params)
    with np.load(path) as a: learned=forecast_errors(predict(v,a))
    report=dict(training_examples=len(x),validation_examples=len(v),horizons=HORIZONS,
                metric="Mean distance in physical metres to the ball at the specified native tick.",
                stationary=forecast_errors(np.zeros_like(t)),constant_velocity=forecast_errors(motionv),
                damped_velocity=forecast_errors(damped),learned=learned)
    save(OUT/"forecast-errors.json",report)
    save(OUT/"model.json",dict(path=str(path.relative_to(ROOT)),sha256=sha256(path.read_bytes()).hexdigest()))
    print("Held-out forecast errors",report,flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(training=TRAIN,validation=VALID,policies=[str(p.relative_to(ROOT)) for p in POLICIES],
         horizons=HORIZONS,predictors="Current visible ball and player positions and velocities. Future play supplies labels only."))
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(collect,TRAIN+VALID))
    fit()
