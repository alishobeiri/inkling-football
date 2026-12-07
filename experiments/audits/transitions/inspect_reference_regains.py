"""Read a frozen reference player's first button and follow-up aim at Inkling's contested regains."""
from collections import Counter,deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from central_regain import regain
from match_store import load_match,save
from player_context import ACTION_KEYS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/tinker-imitation/concession-risk/circulation/own-half-loss-prevention/reference-first-touch"
REFERENCE=ROOT/".deps/tamakeri-reference"


def snapshots(path):
    from evaluate_inkling import SCENARIO,simulator_slot
    from football_loop import football,state
    from phase_controls import native_controls,options
    game=load_match(path)
    rows=game["decisions"]
    name,ids,_=native_controls(*options(game["features"]))
    seed=game["seed"]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            memory=deque(maxlen=8)
            previous=0
            for i,r in enumerate(rows):
                memory.append((obs,previous))
                f=regain(rows,i)
                if f and i<len(rows)-150:
                    assert state(obs,12,game["features"])==r["state"]
                    if all(a is not None for _,a in memory):
                        print(json.dumps([i,list(memory)],default=lambda v:v.tolist()),flush=True)
                previous=ACTION_KEYS.index(r["reply"]) if r["reply"] in ACTION_KEYS else None
                obs=env.step(ids[r["action"]])[0][0]
            assert state(obs,12,game["features"])==game["final_state"]
        finally:
            env.close()


def model_and_env():
    import torch
    sys.path.insert(0,str(REFERENCE))
    from football_ikki import Environment
    ref=Environment(dict(limit_steps=3002))
    model=ref.net()(ref)
    model.load_state_dict(torch.load(REFERENCE/"models/1679.pth",map_location="cpu",weights_only=True))
    model.eval()
    return ref,model


def ranks(ref,model,history):
    ref.states=[]
    for obs,action in history:
        obs["sticky_actions"]=obs["sticky_actions"][:10]
        ref.play_info([dict(observation=dict(controlled_players=1,players_raw=[obs]),action=[action]),None])
    logits,_,_,_=model.inference(ref.observation(0),None)
    legal=sorted(ref.legal_actions(0),key=lambda k:logits[k],reverse=True)
    top=[]
    for j in legal[:3]:
        button,follow=ref.special_to_actions(j)
        top.append(dict(key=ACTION_KEYS[button],next_key=None if follow is None else ACTION_KEYS[follow],score=float(logits[j])))
    return top


def annotate(path,dest):
    if dest.is_file():
        return
    import torch
    ref,model=model_and_env()
    records=[]
    with subprocess.Popen([str(ROOT/".football/bin/python"),__file__,"--native",str(path)],
                          text=True,stdout=subprocess.PIPE,cwd=ROOT) as child:
        with torch.inference_mode():
            for line in child.stdout:
                tick,history=json.loads(line)
                records.append(dict(tick=tick,top=ranks(ref,model,history)))
        if child.wait():
            raise RuntimeError(f"Native reconstruction failed for {path}")
    save(dest,dict(source=str(path),records=records))


def run():
    import torch
    from test_central_regain import OUT as CENTRAL,BASE
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    sets=dict(development=sorted((CENTRAL/"development/regular").glob("match-*.json")),
              confirmation=sorted(BASE.glob("match-*.json")))
    assert list(map(len,sets.values()))==[16,40] and len({p.stem for v in sets.values() for p in v})==56
    save(OUT/"design.json",dict(seeds={k:[p.stem for p in v] for k,v in sets.items()},checkpoint="1679.pth",
        method="Replay the exact native match and query the frozen TamakEri reference offline at each "
        "pressured central own-half regain using the eight original raw observations and actual preceding "
        "native actions. Skip windows containing any button outside its original vocabulary. Store the "
        "joint kick and follow-up aim. The reference never controls these games."))
    for stage,paths in sets.items():
        dest=OUT/stage
        dest.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs=[pool.submit(annotate,p,dest/p.name) for p in paths]
            for j in jobs:
                j.result()
        tally=Counter()
        for p in paths:
            game=load_match(p)
            rows=game["decisions"]
            for e in json.loads((dest/p.name).read_text())["records"]:
                i=e["tick"]
                top=e["top"][0]
                f=regain(rows,i)
                tally.update(cases=1,same_button=top["key"]==rows[i]["reply"],
                             planned_aim=top["next_key"] is not None,short=top["key"]=="p",
                             same_outlet=top["key"]=="p" and top["next_key"] is not None and top["next_key"]==f["aim"])
                tally["button_"+top["key"]]+=1
        save(OUT/(stage+"-choices.json"),tally)
        print(stage,tally,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--native"]:
        snapshots(Path(sys.argv[2]))
    else:
        run()
