"""Record the reference player's whole legal action ranking at defensive decisions on new medium seeds."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import save
from player_context import ACTION_KEYS

BASE = ROOT / "runs/tinker-imitation/scout-corrected-goal-search"
OUT = BASE.parent / "defensive-reference-rankings"
REFERENCE = ROOT / ".deps/tamakeri-reference"


def stream(seed):
    from demonstration_context import measurements
    from demonstration_scout import scores, weights
    from evaluate_inkling import SCENARIO, simulator_slot
    from football_loop import football, state
    from team_motion import observe
    cfg = json.loads((BASE/"features.json").read_text())
    info = cfg["demonstration_scout"]
    params = weights(info["path"], info["sha256"])
    history = []
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs = env.reset()[0]
            for tick in range(3001):
                s = state(obs,12,cfg)
                original = scores(measurements(s,history),params)
                action = int(original.argmax())
                features = None
                # Keep all near-box decisions. Thin quieter situations to reduce duplicated motion.
                if (s["mode"]=="normal" and s["ball"][0]<.05 and
                        (s["ball"][0]<-.57 or tick%3==0)):
                    f = observe(s,history)
                    features = list(f.values())
                print(json.dumps([action,obs,features,original.tolist() if features else None],
                                 default=lambda v:v.tolist()),flush=True)
                history=(history+[dict(state=s,reply=ACTION_KEYS[action])])[-4:]
                result,_,done,_=env.step(action)
                obs=result[0]
                assert done==(tick==3000)
            print(json.dumps(dict(final=list(map(int,obs["score"])),fields=list(f))),flush=True)
        finally:
            env.close()


def collect(seed):
    path = OUT/f"seed-{seed}.npz"
    if path.exists():
        return
    sys.path.insert(0,str(REFERENCE))
    import torch
    from football_ikki import Environment
    torch.set_num_threads(1)
    ref = Environment(dict(limit_steps=3002))
    model = ref.net()(ref)
    model.load_state_dict(torch.load(REFERENCE/"models/1679.pth",map_location="cpu",weights_only=True))
    model.eval()
    xs, logits, regular, ticks, plans = [], [], [], [], []
    previous = 0
    result = None
    with subprocess.Popen([str(ROOT/".football/bin/python"),__file__,"--engine",str(seed)],
                          text=True,stdout=subprocess.PIPE) as child:
        try:
            with torch.inference_mode():
                for tick,line in enumerate(child.stdout):
                    entry=json.loads(line)
                    if isinstance(entry,dict):
                        result=entry
                        break
                    action,obs,features,original=entry
                    ref.play_info([dict(observation=dict(controlled_players=1,players_raw=[obs]),action=[previous]),None])
                    previous=action
                    if features is None:
                        continue
                    all_logits,_,_,_=model.inference(ref.observation(0),None)
                    # A kick can have several possible next directions. Retain the strongest plan for
                    # each first button so the 19-way ranking has the same top choice as the reference.
                    native=np.full(19,-1000.,dtype=np.float32)
                    follow=np.full(19,-1,dtype=np.int8)
                    legal=ref.legal_actions(0)
                    best=max(legal,key=lambda k:all_logits[k])
                    for joint in legal:
                        button,then=ref.special_to_actions(joint)
                        if all_logits[joint]>native[button]:
                            native[button]=all_logits[joint]
                            follow[button]=-1 if then is None else int(then)
                    assert native[int(ref.special_to_actions(best)[0])]==max(native)
                    xs.append(features);regular.append(original);ticks.append(tick)
                    logits.append(native);plans.append(follow)
            if child.wait() or result is None:
                raise RuntimeError(f"Incomplete native game {seed}")
        finally:
            if child.poll() is None:
                child.terminate()
    tmp=path.with_suffix(".pending.npz")
    np.savez_compressed(tmp,x=np.asarray(xs,dtype=np.float32),teacher=np.stack(logits),
        scout=np.asarray(regular,dtype=np.float32),next_key=np.stack(plans),ticks=np.asarray(ticks),
        score=result["final"],fields=np.asarray(result["fields"]))
    tmp.replace(path)
    print(seed,len(xs),result["final"],flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        stream(int(sys.argv[2]))
    else:
        train=list(range(4701,4737))
        valid=list(range(4737,4749))
        OUT.mkdir(exist_ok=True)
        save(OUT/"design.json",dict(training=train,validation=valid,teacher="TamakEriFever 1679",
             labels="Maximum legal joint-plan logit per native first button and conditional second-button direction.",
             played_by="Frozen goal-tuned adviser, independently of the teacher labels. Every teacher input uses the actual past actions."))
        order=[s for i,v in enumerate(valid) for s in (*train[3*i:3*i+3],v)]
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(collect,order))
