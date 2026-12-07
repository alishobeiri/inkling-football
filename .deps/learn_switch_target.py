"""Learn the native single-player switch destination from paired presses in verified match replays."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import random
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import load_match,save
from opponent_receiver import probabilities
from single_player_switch import target_midfielder
from switch_forecast import encode

RUN=ROOT/"runs/tinker-imitation"
PAIR=RUN/"goal-tuned-pair-distillation"
OUT=RUN/"concession-risk/midfield-screen/switch-forecast"


def design():
    spec=OUT/"design.json"
    if spec.exists():
        return json.loads(spec.read_text())
    paths={}
    for sub in ("opponent-pass-forecast/baseline","opponent-ball-forecast/baseline","kick-memory/baseline",
                "goal-tuned-pair-distillation/ground-reception-coaching/baseline",
                "goal-tuned-pair-distillation/pass-outcomes/full-matches/baseline",
                "goal-tuned-pair-distillation/counterpress-after-turnovers/live/baseline"):
        for p in sorted((RUN/sub).glob("match-*.json")):
            seed=int(p.stem.split("-")[-1]);paths.setdefault(str(seed),str(p.relative_to(ROOT)))
    seeds=sorted(map(int,paths))
    random.Random(485197).shuffle(seeds)
    assert len(seeds)>=80
    d=dict(training=seeds[:44],tuning=seeds[44:56],test=seeds[56:80],paths=paths,
           target="The actual next active shirt after pressing native w, including automatic possession changes. All features precede the press. Compare nearest eligible teammate and persistence, score initial presses and retries separately. Split by full match seed.")
    save(spec,d)
    return d


def collect(job):
    from demonstration_scout import messages
    from evaluate_inkling import simulator_slot,SCENARIO
    from football_loop import football,state
    from phase_controls import native_controls,keys_for
    from sampling_protocol import policy_id
    seed,path=job;out=OUT/f"seed-{seed}.npz"
    if out.exists():
        return
    g=load_match(ROOT/path);rows=g["decisions"];cfg=g["features"];assert len(rows)==g["frames"]==3001 and g["finished"]
    replies=json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    cp=(PAIR/"sampler-checkpoint.txt").read_text().strip()
    assert replies["policy"]==policy_id(cp,g["system_prompt"]) and g["system_prompt"]==replies["system"]
    game=dict(features=cfg,view=12,system_prompt=g["system_prompt"])
    name,indices,_=native_controls(False,True);codes={k:indices[a] for k,a in keys_for(False,True).items()}
    def choose(s,h):
        game["decisions"]=h+[dict(state=s)]
        return replies["keys"][messages(game,len(h))[-1]["content"]]
    recorded={};prev=-50
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            raw=env.reset()[0]
            for i,row in enumerate(rows):
                s=row["state"]
                if (i<2985 and i-prev>=14 and s["mode"]=="normal" and s["possession"][0]==1 and
                    s["active"]!=0 and s["ball"][0]<.12):
                    prev=i
                    assert state(raw,12,cfg)==s
                    snap=env.get_state()
                    initial_target=target_midfielder(s)
                    for gap in (1,3):
                        env.set_state(snap);cur=s;h=rows[max(0,i-12):i]
                        for j in range(1+3*gap):
                            if cur["mode"]!="normal" or cur["possession"][0]!=1 or cur["active"]==0:
                                break
                            tap=j%gap==0
                            k="w" if tap else choose(cur,h)
                            raw2,_,done,_=env.step(codes[k]);assert not done
                            nxt=state(raw2[0],12,cfg)
                            if tap:
                                x,m=encode(cur,h);assert m[nxt["active"]]
                                recorded[(i,x.tobytes(),m.tobytes(),nxt["active"])]=(x,m,nxt["active"],
                                    cur["active"],j>0,initial_target if initial_target is not None else -1)
                            h=(h+[dict(state=cur,reply=k)])[-12:];cur=nxt
                    env.set_state(snap)
                raw2,_,done,_=env.step(indices[row["action"]]);raw=raw2[0]
                assert done==(i==3000)
            assert state(raw,12,cfg)==g["final_state"]
        finally:
            env.close()
    keys=("x","mask","y","active","retry","target")
    values={k:np.asarray(v) for k,v in zip(keys,zip(*recorded.values()),strict=True)}
    temp=out.with_suffix(".pending.npz");np.savez_compressed(temp,**values);temp.replace(out)


def fit(d):
    import torch
    from torch import nn
    torch.manual_seed(17157);torch.set_num_threads(2)
    keys=("x","mask","y","active","retry","target")
    def load(seeds):
        arrays=[]
        for s in seeds:
            with np.load(OUT/f"seed-{s}.npz",allow_pickle=False) as data:
                arrays.append([data[k] for k in keys])
        return [np.concatenate(rows) for rows in zip(*arrays)]
    train,val,test=map(load,(d["training"],d["tuning"],d["test"]))
    mean=train[0][train[1]].mean(0);scale=np.maximum(train[0][train[1]].std(0),.04)
    def tensors(a):
        return (torch.from_numpy(np.clip((a[0]-mean)/scale,-8,8)),
                torch.from_numpy(a[1]),torch.from_numpy(a[2]).long())
    x,m,y=tensors(train);v,vm,t=tensors(val)
    model=nn.Sequential(nn.Linear(x.shape[-1],64),nn.ReLU(),nn.Linear(64,40),nn.ReLU(),nn.Linear(40,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.0015);best=float("inf")
    for epoch in range(45):
        for ix in torch.randperm(len(x)).split(256):
            z=model(x[ix])[...,0].masked_fill(~m[ix],-1e5)
            loss=nn.functional.cross_entropy(z,y[ix]);opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            z=model(v)[...,0].masked_fill(~vm,-1e5);nll=nn.functional.cross_entropy(z,t).item()
            if nll<best:
                best=nll;w=dict(mean=mean,scale=scale)
                for j,layer in enumerate(model[::2]):
                    w[f"w{j}"]=layer.weight.numpy().T.copy();w[f"b{j}"]=layer.bias.numpy().copy()
                assert np.allclose(probabilities(val[0][:16],val[1][:16],w),z[:16].softmax(-1).numpy(),atol=1e-5)
    target=OUT/"switch.npz";np.savez_compressed(target,**w)
    def summarize(a):
        mat,mask,label,active,retry,dest=a
        p=probabilities(mat,mask,w);chosen=p.argmax(1)
        dist=mat[:,:,21].copy()  # Distance from each player to the ball.
        dist[~mask]=np.inf;dist[:,0]=np.inf;dist[np.arange(len(dist)),active]=np.inf
        closest=dist.argmin(1)
        groups={}
        for name,subset in (("all",np.ones(len(p),bool)),("initial",~retry),("repeat",retry),
                            ("confident",p.max(1)>=.80),("midfielder_requested",dest>=0)):
            if subset.any():
                groups[name]=dict(positions=int(subset.sum()),exact=float((chosen[subset]==label[subset]).mean()),
                    nearest=float((closest[subset]==label[subset]).mean()),stayed=float((active[subset]==label[subset]).mean()))
        for name,lo,hi in (("unlikely",0,.25),("uncertain",.25,.75),("likely",.75,1.001)):
            prob=p[np.arange(len(p)),dest.clip(0)]
            sub=(dest>=0)&(prob>=lo)&(prob<hi)
            groups[name]=dict(positions=int(sub.sum()),reached=int((label[sub]==dest[sub]).sum()))
        return groups
    save(OUT/"model.json",dict(path=str(target.relative_to(ROOT)),sha256=sha256(target.read_bytes()).hexdigest()))
    stats=dict(training_positions=len(x),tuning=summarize(val),held_out=summarize(test))
    save(OUT/"held-out.json",stats);print(json.dumps(stats),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True);d=design()
    if sys.argv[1:]==["--fit"]:
        due=time.monotonic()+10800
        while not all((OUT/f"seed-{s}.npz").exists() for group in ("training","tuning","test") for s in d[group]):
            if time.monotonic()>due:raise TimeoutError("Native switch sampling unfinished")
            time.sleep(3)
        fit(d)
    else:
        seeds=[s for g in ("training","tuning","test") for s in d[g]]
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(collect,[(s,d["paths"][str(s)]) for s in seeds]))
