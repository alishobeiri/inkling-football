"""Label football actions by replaying alternative controls from native simulator snapshots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sqlite3

from evaluate_inkling import simulator_slot
from football_loop import football, INKLING, state
from match_store import load_match, save
from player_context import messages_at
from pressure_controls import PRESSURE_RULES, keys_for, native_controls
from sampling_protocol import policy_id

WINDOW = 64
DEVELOPMENT = range(42, 70)


def collect(job):
    source, output, cache, seed = job
    path = output / f"seed-{seed}.json"
    if path.exists():
        return
    game = load_match(source / f"match-{seed}.json")
    settings = json.loads((source / "settings.json").read_text())
    features = game["features"]
    assert set(features) == {"late_steps_left", "phases", "pressure", "clearance"}
    assert settings["interval"] == 2 and game["finished"] and seed in DEVELOPMENT
    system = game["system_prompt"]
    lookup = {}
    with sqlite3.connect(f"file:{cache.resolve()}?mode=ro", uri=True) as db:
        for prompt in (system, system + "\n" + PRESSURE_RULES):
            query = "SELECT observation,result FROM decisions WHERE policy=?"
            lookup[prompt] = {s:json.loads(r)["key"] for s,r in db.execute(query, (policy_id(INKLING,prompt),))}
    rows = game["decisions"]
    observations = [r["state"] for r in rows] + [game["final_state"]]
    starts = set()
    for i in range(len(rows)):
        if observations[i]["score"] != observations[i+1]["score"]:
            # Sample the buildup to both our goals and theirs, only on development matches.
            starts.update(j for j in range(i-28, i+1, 2) if j >= 0)
    name, indices, _ = native_controls(True)
    actions = keys_for(True)
    examples = []
    checked = missing = 0
    with simulator_slot():
        env = football.create_environment(env_name=settings["scenario"], representation="raw",
            other_config_options={"game_engine_random_seed":seed, "episode_number":seed%2,
                                  "action_set":name,"render_resolution_x":960,"render_resolution_y":540})
        try:
            obs = env.reset()[0]
            def advance(key):
                result, _, done, _ = env.step(indices[actions[key]])
                if not done:
                    result, _, done, _ = env.step(0)
                return result[0], done

            def trial(snapshot, key, original_score):
                env.set_state(snapshot)
                for _ in range(WINDOW//2):
                    nxt, done = advance(key)
                    a,b = map(int,nxt["score"])
                    delta = (a-original_score[0])-(b-original_score[1])
                    if delta or done:
                        return delta
                    g = dict(game, decisions=[{"state":state(nxt,game["view"],features)}])
                    m = messages_at(g,0)
                    key = lookup[m[0]["content"]].get(m[1]["content"])
                    if key is None:
                        return None
                return 0

            for i,row in enumerate(rows):
                if i in starts and row["state"]["mode"] == "normal":
                    if state(obs,game["view"],features) != row["state"]:
                        raise ValueError(f"Source replay diverged at {seed}/{row['frame']}")
                    msg = messages_at(game,i)
                    options = list(dict.fromkeys(re.findall(r"(?<!\w)([0-9a-zA-Z])=", msg[-1]["content"])))
                    if len(options)>1 and all(k in actions for k in options) and row["reply"] in options:
                        checked += 1
                        snapshot = env.get_state()
                        rewards = {k:trial(snapshot,k,row["state"]["score"]) for k in options}
                        env.set_state(snapshot)
                        if None in rewards.values():
                            missing += 1
                        else:
                            # Confirm the restored baseline agrees with the recorded first goal inside the window.
                            end = min(i+WINDOW//2,len(rows))
                            score = next((s["score"] for s in observations[i+1:end+1]
                                          if s["score"] != row["state"]["score"]), row["state"]["score"])
                            delta = (score[0]-row["state"]["score"][0]) - (score[1]-row["state"]["score"][1])
                            if rewards[row["reply"]] != delta:
                                raise ValueError(f"Branch replay differed from source at {seed}/{row['frame']}")
                            winners = [k for k in options if rewards[k] == max(rewards.values())]
                            if len(winners) == 1:
                                examples.append(dict(frame=row["frame"],prompt=msg,base=row["reply"],
                                                     target=winners[0],returns=rewards))
                obs, done = advance(row["reply"])
            assert done and list(obs["score"]) == game["score"]
        finally:
            env.close()
    save(path,dict(seed=seed,checked=checked,missing=missing,examples=examples))
    print(f"Seed {seed}, {len(examples)} decisive positions among {checked} tested",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    p.add_argument("--jobs",type=int,default=4)
    args = p.parse_args()
    if not set(args.seeds).issubset(DEVELOPMENT):
        p.error("This dataset uses only the original development seeds 42 through 69.")
    args.output.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(collect,[(args.source,args.output,args.cache,s) for s in args.seeds]))
