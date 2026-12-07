"""Ask the reference player to label situations visited by a smaller demonstration policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import save
from player_context import ACTION_KEYS

RUN = ROOT/"runs/tinker-imitation"
BASE = RUN/"tree-192"
OUT = RUN/"corrections"
REFERENCE = ROOT/".deps/tamakeri-reference"


def engine(seed,base,out):
    from demonstration_context import leaf, measurements
    from evaluate_inkling import simulator_slot, SCENARIO
    from football_loop import football, state
    cfg=json.loads((base/"features.json").read_text())
    if "demonstration_scout" in cfg:
        from demonstration_scout import scores,weights
        info=cfg["demonstration_scout"]
        params=weights(info["path"],info["sha256"])
        def choose(f):
            return int(scores(f,params).argmax())
    else:
        training=json.loads((base/"leaf-audit.json").read_text())["training"]
        majority={int(n):ACTION_KEYS.index(max(counts,key=counts.get)) for n,counts in training.items()}
        def choose(f):
            return majority[leaf(f,cfg["demonstration_context"])]
    h=[]
    x=[]
    label=[]
    executed=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for tick in range(3001):
                s=state(obs,12,cfg)
                f=measurements(s,h)
                student=choose(f)
                print(json.dumps([student,obs],default=lambda v:v.tolist()),flush=True)
                answer=sys.stdin.readline()
                if not answer:
                    return
                target,button=json.loads(answer)
                assert 0<=target<19 and 0<=button<19
                h=(h+[dict(state=s,reply=ACTION_KEYS[button])])[-4:]
                x.append(list(f.values()))
                label.append(target)
                executed.append(button)
                batch,_,done,_=env.step(button)
                obs=batch[0]
                assert done==(tick==3000)
            score=list(map(int,obs["score"]))
        finally:
            env.close()
    path=out/f"seed-{seed}.npz"
    temp=path.with_suffix(".pending.npz")
    np.savez_compressed(temp,x=np.array(x,dtype=np.float32),y=np.array(label,dtype=np.int8),
                        executed=np.array(executed,dtype=np.int8),fields=np.array(list(f)),score=score)
    temp.replace(path)


def collect(job):
    seed,base,out,rate=job
    path=out/f"seed-{seed}.npz"
    if path.exists():
        return
    sys.path.insert(0,str(REFERENCE))
    import torch
    from football_ikki import Environment
    ref=Environment(dict(limit_steps=3002))
    model=ref.net()(ref)
    model.load_state_dict(torch.load(REFERENCE/"models/1679.pth",map_location="cpu",weights_only=True))
    model.eval()
    rng=random.Random(seed)
    prev=0
    reserved=None
    with subprocess.Popen([str(ROOT/".football/bin/python"),__file__,"--engine",str(seed),str(base),str(out)],text=True,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
        try:
            with torch.inference_mode():
                for tick,line in enumerate(child.stdout):
                    student,obs=json.loads(line)
                    raw=dict(controlled_players=1,players_raw=[obs])
                    ref.play_info([dict(observation=raw,action=[prev]),None])
                    if reserved is None:
                        probs,_,_,_=model.inference(ref.observation(0),None)
                        choice=max(ref.legal_actions(0),key=lambda a:probs[a])
                        teacher,reserved=ref.special_to_actions(choice)
                    else:
                        teacher,reserved=reserved,None
                    if tick%28==0:
                        follow_teacher=rng.random()<rate
                    prev=int(teacher) if follow_teacher else student
                    if prev!=teacher:
                        reserved=None
                    child.stdin.write(json.dumps([int(teacher),prev])+"\n")
                    child.stdin.flush()
            if child.wait() or not path.is_file():
                raise RuntimeError(f"Incomplete correction game {seed}")
        finally:
            if child.poll() is None:
                child.terminate()
    with np.load(path) as batch:
        print(seed,batch["score"].tolist(),float(np.mean(batch["y"]==batch["executed"])),flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(int(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument("--student",default=BASE.name)
        parser.add_argument("--output",default=OUT.name)
        parser.add_argument("--first-seed",type=int,default=3151)
        parser.add_argument("--count",type=int,default=24)
        parser.add_argument("--teacher-rate",type=float,default=.35)
        args=parser.parse_args()
        out=RUN/args.output;base=RUN/args.student
        out.mkdir(parents=True,exist_ok=True)
        seeds=list(range(args.first_seed,args.first_seed+args.count))
        design=dict(seeds=seeds,student=str(base.relative_to(ROOT)),teacher="TamakEriFever 1679",
             teacher_probability=args.teacher_rate,block_ticks=28,labels="Teacher observes the actual executed controls and current state.")
        if (out/"design.json").exists() and json.loads((out/"design.json").read_text())!=design:
            parser.error("The collection directory already uses a different design")
        save(out/"design.json",design)
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(collect,[(s,base,out,args.teacher_rate) for s in seeds]))
