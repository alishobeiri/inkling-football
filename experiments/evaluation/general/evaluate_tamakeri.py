"""Benchmark the published TamakEri single-player policy on Inkling's medium training games."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import save

SOURCE = ROOT/".deps/tamakeri-reference"
OUT = ROOT/"runs/training-reference/tamakeri-medium"


def simulate(seed, difficulty="medium"):
    from evaluate_inkling import DIFFICULTIES, simulator_slot
    from football_loop import football
    with simulator_slot():
        env = football.create_environment(env_name=DIFFICULTIES[difficulty],representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs = env.reset()[0]
            for tick in range(3001):
                print(json.dumps(obs,default=lambda value:value.tolist()),flush=True)
                key = sys.stdin.readline()
                if not key:
                    return
                action = int(key)
                if not 0<=action<19:
                    raise ValueError("Expected a native single-player action")
                batch,_,done,_ = env.step(action)
                obs = batch[0]
                if done:
                    assert tick==3000
                    print(json.dumps({"final":list(map(int,obs["score"]))}),flush=True)
                    return
            raise ValueError("Missing final whistle")
        finally:
            env.close()


def evaluate(seed,output=OUT,difficulty="medium"):
    path = output/f"seed-{seed}.json"
    if path.exists():
        return
    sys.path.insert(0,str(SOURCE))
    import torch
    torch.set_num_threads(1)
    from football_ikki import Environment
    env = Environment(dict(limit_steps=3002))
    model = env.net()(env)
    model.load_state_dict(torch.load(SOURCE/"models/1679.pth",map_location="cpu",weights_only=True))
    model.eval()
    actions = []
    reserved = None
    with subprocess.Popen([str(ROOT/".football/bin/python"),__file__,"--engine",str(seed),difficulty],text=True,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as native:
        try:
            with torch.inference_mode():
                for line in native.stdout:
                    obs = json.loads(line)
                    if "final" in obs:
                        score = obs["final"]
                        break
                    raw = dict(controlled_players=1,players_raw=[obs])
                    env.play_info([dict(observation=raw,action=actions[-1:] or [0]),None])
                    if reserved is None:
                        logits,_,_,_ = model.inference(env.observation(0),None)
                        chosen = max(env.legal_actions(0),key=lambda action:logits[action])
                        button,reserved = env.special_to_actions(chosen)
                    else:
                        button,reserved = reserved,None
                    actions.append(int(button))
                    native.stdin.write(str(int(button))+"\n")
                    native.stdin.flush()
            if native.wait() or len(actions)!=3001:
                raise RuntimeError("Incomplete reference match")
        finally:
            if native.poll() is None:
                native.terminate()
    save(path,dict(agent="TamakEriFever reference",source="YuriCat/TamakEriFever",
                   commit="fe0d2af3d2fbeaf107f79587e7636e421fb40bce",checkpoint="1679.pth",
                   difficulty=difficulty,seed=seed,frames=len(actions),score=score,actions=actions))
    print(seed,score,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":
        simulate(int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else "medium")
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(evaluate,map(int,sys.argv[1:])))
