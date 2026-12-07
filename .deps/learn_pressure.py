"""Measure two short defensive plans in restored training positions, then let frozen Inkling finish each play."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import INKLING, football, state
from match_store import load_match, save
from player_context import messages_at
import press_read
import shooting_window
from pressure_controls import PRESSURE_RULES, keys_for, native_controls
from sampling_protocol import policy_id

ROOT_RUN = ROOT/"runs/reliability/pressure-replays"
SOURCE = ROOT_RUN/"training-reference"
SHOOTING = "--shooting" in sys.argv
PHASE = shooting_window if SHOOTING else press_read
OUT = ROOT_RUN/("shooting-branches" if SHOOTING else "branches")
HORIZON = 48 if SHOOTING else 128
COMMIT = 12


def positions(game):
    buckets = [[], [], []]
    for i, row in enumerate(game["decisions"]):
        s = row["state"]
        if not PHASE.eligible(s) or s["steps_left"] < HORIZON+2:
            continue
        if SHOOTING and any(r["reply"]=="s" and r["state"]["active"]==s["active"]
                            for r in game["decisions"][max(0,i-5):i]):
            continue
        bx = s["ball"][0]
        low, high = (.62,.77) if SHOOTING else (-.52,-.12)
        buckets[0 if bx < low else 1 if bx < high else 2].append(i)
    rng = random.Random(game["seed"])
    chosen = set()
    for bucket in buckets:
        rng.shuffle(bucket)
        n = 0
        for i in bucket:
            if any(abs(i-j)<12 for j in chosen):
                continue
            chosen.add(i)
            n += 1
            if n == 8:
                break
    return chosen


def measures(scores, regained):
    return dict(scored=int(scores[0]),conceded=int(scores[1]),early_regain=bool(regained))


def plan_action(s,plan,tick):
    if SHOOTING:
        if plan=="shoot":
            return "s" if tick==0 else None
        if tick<4:
            return shooting_window.geometry(s)["carry"]
        return "s" if tick==4 else None
    if tick>=COMMIT:
        return None
    g = press_read.geometry(s)
    if plan == "recover":
        return "C" if "pressure" in s["sticky"] else g["cover"]
    return g["chase"] if "pressure" in s["sticky"] else "c"

def collect(seed):
    path = OUT/f"seed-{seed}.json"
    if path.exists():
        return
    game = load_match(SOURCE/f"match-{seed}.json")
    assert game["finished"] and game["frames"] == 3001
    rows, cfg, sys_text = game["decisions"],game["features"],game["system_prompt"]
    select = positions(game)
    cache_path = ROOT/"runs/reliability/v03/hosted-actions.sqlite"
    answers = {}
    with sqlite3.connect(f"file:{cache_path}?mode=ro",uri=True) as db:
        for prompt in (sys_text,sys_text+"\n"+PRESSURE_RULES):
            answers[prompt] = {text:json.loads(r)["key"] for text,r in db.execute(
                "SELECT observation,result FROM decisions WHERE policy=?",(policy_id(INKLING,prompt),))}
    name, indices, _ = native_controls(True)
    actions = {k:indices[a] for k,a in keys_for(True).items()}
    single = dict(view=game["view"],features=cfg,system_prompt=sys_text,decisions=[{}])
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,
            "render_resolution_x":960,"render_resolution_y":540})
        def advance(key):
            obs,_,done,_ = env.step(actions[key])
            if not done:
                obs,_,done,_ = env.step(0)
            return obs[0],done
        def rollout(snapshot, start, plan):
            env.set_state(snapshot)
            s = start
            regained = False
            same_duel = True
            for tick in range(0,HORIZON,2):
                same_duel = same_duel and s["mode"]=="normal" and s["active"]==start["active"] and s["possession"]==start["possession"]
                key = plan_action(s,plan,tick) if same_duel else None
                if key is None:
                    single["decisions"][0]["state"] = s
                    instruction, request = messages_at(single,0)
                    key = answers[instruction["content"]].get(request["content"])
                    if key is None:
                        return None
                ob,done = advance(key)
                s = state(ob,game["view"],cfg)
                regained |= tick+2<=32 and s["possession"][0]==0
                if done:
                    raise ValueError("Branch reached full time prematurely")
            return measures([a-b for a,b in zip(s["score"],start["score"])],regained)
        try:
            ob = env.reset()[0]
            cases = []
            for i,row in enumerate(rows):
                if i in select:
                    s = row["state"]
                    if state(ob,game["view"],cfg)!=s:
                        raise ValueError(f"Source replay diverged for {seed}/{i}")
                    snap = env.get_state()
                    plans = ("shoot","drive") if SHOOTING else ("press","recover")
                    results = {plan:rollout(snap,s,plan) for plan in plans}
                    env.set_state(snap)
                    if all(result is not None for result in results.values()):
                        end = rows[i+HORIZON//2]["state"]
                        results["base"] = measures([a-b for a,b in zip(end["score"],s["score"])],
                            any(r["state"]["possession"][0]==0 for r in rows[i+1:i+17]))
                        cases.append(dict(frame=row["frame"],features=PHASE.geometry(s),base_key=row["reply"],plans=results))
                ob,done = advance(row["reply"])
            assert done and list(ob["score"]) == game["score"]
        finally:
            env.close()
    save(path,dict(seed=seed,selected=len(select),fully_paired=len(cases),cases=cases))
    print(f"{seed}: {len(cases)} paired situations",flush=True)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    design = json.loads((ROOT_RUN/"design.json").read_text())
    seeds = design["training_seeds"]+design["branch_validation_seeds"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(collect,seeds))
