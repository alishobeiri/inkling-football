"""Replay one confirmed whistle from the exact decision, keeping the referee active in both paths."""
import json
from pathlib import Path
import sys
from compare_dribble_pursuit import ROOT
from branch_return_run import collect
from diagnose_frozen_difficulty import CACHE
from evaluate_inkling import DecisionCache
from match_store import load_match, save
from offside_guard import SYSTEM
from onside_windup import SYSTEM as WINDUP_SYSTEM, messages as pending_messages
from phase_controls import native_controls, options, keys_for
from player_context import messages_at

OUT = ROOT / "runs/hard-development/onside-at-kick"
SOURCE = ROOT / "runs/hard-development/keeper-loft-target/development/hard/usual/match-15805.json"
START, WHISTLE, END = 32, 38, 66

def engine(path, group):
    from football_loop import football, state
    g = load_match(path)
    rows, fs = g["decisions"], g["features"]
    keymap = keys_for(*options(fs))
    name, ids, _ = native_controls(*options(fs))
    env = football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],
            representation="raw", other_config_options={"action_set":name,"game_engine_random_seed":g["seed"],
            "episode_number":g["seed"]%2,"render_resolution_x":960,"render_resolution_y":540})
    try:
        raw = env.reset()[0]
        start = 19 if group == "early-redirect" else START
        for row in rows[:start]:
            raw = env.step(ids[row["action"]])[0][0]
        origin = state(raw, 12, fs)
        assert origin == rows[start]["state"] and rows[start]["reply"]=="p"
        snap = env.get_state()
        branches = {}
        for mode in ("usual", "guard"):
            env.set_state(snap)
            z=origin
            local=rows[:start].copy()
            config=fs if mode=="usual" else dict(fs,offside_guard={"system": SYSTEM})
            trace=[]
            for i in range(start, END):
                local.append(dict(frame=i,state=z))
                game=dict(g,features=config,decisions=local)
                req=None
                if mode=="guard" and group=="early-redirect":
                    req=pending_messages(dict(game,features=dict(config,onside_windup={"system":WINDUP_SYSTEM})),i)
                if req is None:
                    req=messages_at(game,i)
                if mode=="usual":
                    assert z==rows[i]["state"]
                    key=rows[i]["reply"]
                else:
                    print(json.dumps([r["content"] for r in req]),flush=True)
                    key=json.loads(input())
                local[-1].update(reply=key,action=keymap[key])
                trace.append(dict(tick=i, key=key, observation=req[-1]["content"], possession=z["possession"], mode=z["mode"]))
                next_state=state(env.step(ids[keymap[key]])[0][0],12,fs)
                if i==WHISTLE and mode=="usual":assert next_state["mode"]=="free_kick"
                z=next_state
            branches[mode]=trace
        save(OUT/group/path.name.replace("match-","seed-"),dict(records=[{"seed":g["seed"],"start": start,"verified_offside_step":WHISTLE,"branches":branches}]))
    finally:
        env.close()

if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]), sys.argv[3])
    else:
        from dotenv import load_dotenv
        load_dotenv(ROOT/".env")
        cache=DecisionCache(CACHE,"",(SOURCE.parent/"sampler-checkpoint.txt").read_text().strip())
        try:
            for r in collect([SOURCE],sys.argv[1] if len(sys.argv)>1 else "same-position",cache,OUT,__file__):
                for m,b in r["branches"].items():
                    print(m, b[0],[(i["tick"],i["mode"],i["possession"]) for j,i in enumerate(b) if j and (i["mode"],i["possession"])!=(b[j-1]["mode"],b[j-1]["possession"])],flush=True)
        finally:
            cache.db.close()
