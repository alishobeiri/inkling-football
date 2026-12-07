"""Reconstruct all 22 players in recorded native matches with known demonstrator labels."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_scout import weights
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import save
from mirrored_scout import REMAP
from player_context import ACTION_KEYS
from spatial_scout import inputs

RUN=ROOT/"runs/tinker-imitation"
OUT=RUN/"spatial-scout"


def collect(spec):
    name,seed=spec
    target=OUT/f"seed-{seed}.npz"
    if target.exists():return
    cfg=json.loads((RUN/"scout-corrected-goal-search/features.json").read_text())
    info=cfg["demonstration_scout"];prior=weights(info["path"],info["sha256"])
    with np.load(RUN/name/f"seed-{seed}.npz") as record:
        labels=record["y"]
        if name=="observations":
            trace=json.loads((ROOT/f"runs/training-reference/tamakeri-medium/seed-{seed}.json").read_text())
            actions=trace["actions"];score=trace["score"];assert list(labels)==actions
        else:
            actions=record["executed"];score=record["score"].tolist()
    players=[];masks=[];fields=[];priors=[];ys=[];defending=[]
    history=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for i,(button,label) in enumerate(zip(actions,labels)):
                s=state(obs,12,cfg)
                p,m,x,u,flip=inputs(s,history,prior)
                players.append(p);masks.append(m);fields.append(x);priors.append(u)
                ys.append(REMAP[label] if flip else label)
                defending.append(s["possession"][0]!=0 and s["ball"][0]<.1)
                history=(history+[dict(state=dict(score=s["score"]),reply=ACTION_KEYS[button])])[-4:]
                batch,_,done,_=env.step(int(button));obs=batch[0]
                assert done==(i==3000)
            assert len(ys)==3001 and list(obs["score"])==score
        finally:env.close()
    pending=target.with_suffix(".pending.npz")
    np.savez_compressed(pending,p=np.asarray(players,dtype=np.float16),m=masks,x=np.asarray(fields,dtype=np.float16),
                        u=np.asarray(priors,dtype=np.float16),y=np.asarray(ys,dtype=np.int8),defending=defending)
    pending.replace(target)
    print(seed,score,flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    kick= json.loads((RUN/"kick-memory/design.json").read_text())
    splits={group:[int(v.split("-")[-1]) for v in kick[group]] for group in ("train","tune","test")}
    specs={int(p.stem.split("-")[-1]):(name,int(p.stem.split("-")[-1]))
           for name in ("observations","corrections","corrections-two") for p in (RUN/name).glob("seed-*.npz")}
    order=splits["train"]+splits["tune"]+splits["test"]
    assert len(set(order))==len(specs)==len(order)
    save(OUT/"design.json",dict(**splits,source={s:specs[s][0] for s in order},
        target="TamakEri's native button on the actual observed state. Replay exact executed actions and check full-time scores. Models only read observations and recent past inputs."))
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(collect,[specs[s] for s in order]))
