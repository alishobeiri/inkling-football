"""Identify actual offside whistles by replaying the identical native step with Law 11 disabled."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from match_store import load_match, save
from phase_controls import native_controls, options
from tactical_context import xy


def inspect(path):
    from football_loop import football, state
    game = load_match(path)
    fs = game["features"]
    settings = json.loads((path.parent / "settings.json").read_text())
    name, actions, _ = native_controls(*options(fs))
    env = football.create_environment(env_name=settings["scenario"], representation="raw", other_config_options={
        "game_engine_random_seed": game["seed"], "episode_number": game["seed"] % 2, "action_set": name,
        "render_resolution_x": 960, "render_resolution_y": 540})
    rows = game["decisions"]
    events = []
    try:
        raw = env.reset()[0]
        native = env.unwrapped._env._env
        assert native.config.offsides
        for i, row in enumerate(rows):
            after = rows[i+1]["state"] if i+1 < len(rows) else game["final_state"]
            action = actions[row["action"]]
            if after["mode"] != "free_kick" or row["state"]["mode"] == "free_kick":
                raw = env.step(action)[0][0]
                continue
            assert state(raw, game["view"], fs) == row["state"]
            snap = env.get_state()
            native.config.offsides = False
            try:
                alternative = env.step(action)[0][0]
                continued = int(alternative["game_mode"]) == 0
            finally:
                native.config.offsides = True
                env.set_state(snap)
            raw = env.step(action)[0][0]
            assert state(raw, game["view"], fs) == after
            if continued:
                team_dist = [min(dist(xy(after["ball"]), xy(p)) for p, active in zip(after[t], after[t+"_active"]) if active)
                             for t in ("ours", "theirs")]
                awarded = team_dist.index(min(team_dist)) if abs(team_dist[0]-team_dist[1])*54.4 > 1 else None
                events.append({"decision": i, "awarded_to": awarded, "restart_distance_m": [round(d*54.4, 1) for d in team_dist]})
        assert state(raw, game["view"], fs) == game["final_state"]
    finally:
        env.close()
    return {"seed": game["seed"], "offsides": events}


if __name__ == "__main__":
    out, *files = sys.argv[1:]
    with ProcessPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(inspect, map(Path, files)))
    save(Path(out), records)
    print(len(records), "matches;", {str(t): sum(e["awarded_to"] == t for r in records for e in r["offsides"])
                                      for t in (0, 1, None)}, flush=True)
