"""Compare responses to incoming aerial balls in independent native medium matches."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aerial_defense import button, incoming, read_flight
from demonstration_context import measurements
from demonstration_scout import scores, weights
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football, state
from match_store import save
from player_context import ACTION_KEYS

BASE = ROOT / "runs/tinker-imitation/scout-corrected-goal-search"
OUT = BASE.parent / "aerial-clearance-replays"
PLAYS = ["base", "early_shot", "early_loft", "meet_shot", "meet_loft", "cover_shot"]
HORIZON = 100
PROJECTION = sha256((ROOT / "aerial_defense.py").read_bytes()).hexdigest()


def simulate(seed):
    path = OUT / f"seed-{seed}.json"
    if path.exists() and json.loads(path.read_text()).get("projection") == PROJECTION:
        return
    cfg = json.loads((BASE / "features.json").read_text())
    info = cfg["demonstration_scout"]
    params = weights(info["path"], info["sha256"])
    def usual(s, history):
        return ACTION_KEYS[int(scores(measurements(s, history), params).argmax())]
    def advance(s, history, key):
        obs, _, done, _ = env.step(ACTION_KEYS.index(key))
        h = (history + [dict(state=dict(score=s["score"]), reply=key)])[-4:]
        return state(obs[0], 12, cfg), h, done
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO, representation="raw", other_config_options={
            "game_engine_random_seed": seed, "episode_number": seed % 2, "action_set": "default",
            "render_resolution_x": 960, "render_resolution_y": 540})
        try:
            s = state(env.reset()[0], 12, cfg)
            h = []
            records = []
            last = -HORIZON
            actual = []
            for i in range(3001):
                actual.append(s["score"])
                if incoming(s) and i-last >= HORIZON and i < 3000-HORIZON:
                    snap = env.get_state()
                    outcomes = {}
                    for play in PLAYS:
                        env.set_state(snap)
                        cur, hist = s, h
                        intervention = True
                        recovered = None
                        for j in range(HORIZON):
                            intervention &= (cur["mode"] == "normal" and cur["possession"][0] == -1
                                             and cur["active"] != 0 and cur["ball"][0] < -.55)
                            key = (button(cur, play) if play != "base" and intervention and j < 16
                                   else usual(cur, hist))
                            cur, hist, done = advance(cur, hist, key)
                            assert not done
                            if recovered is None and cur["possession"][0] == 0:
                                recovered = j + 1
                        outcomes[play] = dict(score=cur["score"], recovered=recovered)
                    env.set_state(snap)
                    records.append(dict(frame=i, score=s["score"], facts=read_flight(s)[1], outcomes=outcomes))
                    last = i
                s, h, done = advance(s, h, usual(s,h))
                assert done == (i == 3000)
            assert all(r["outcomes"]["base"]["score"] == actual[r["frame"]+HORIZON] for r in records)
        finally:
            env.close()
    save(path, dict(seed=seed, score=s["score"], cases=records, projection=PROJECTION))
    print(seed, len(records), flush=True)


if __name__ == "__main__":
    train = list(range(4501, 4545))
    valid = list(range(4545, 4565))
    OUT.mkdir(exist_ok=True)
    save(OUT / "design.json", dict(training=train, validation=valid, actions=PLAYS, duration=HORIZON, projection=PROJECTION,
         selection="Unclaimed aerial ball near our box. Cases selected before observing subsequent play.",
         continuation="Same frozen adviser for all continuations. Intervene for at most 16 ticks until possession changes."))
    order = [s for i in range(len(valid)) for s in (*train[i*len(train)//len(valid):(i+1)*len(train)//len(valid)],valid[i])]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(simulate, order))
