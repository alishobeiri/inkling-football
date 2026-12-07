"""Replay actual hard matches to check the shirt selected by a switch before or after a pass."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_inkling import simulator_slot
from match_store import load_match, save
from pass_handoff import defender_distances, situation
from phase_controls import native_controls, options
from tactical_context import xy

OUT = ROOT / "runs/hard-development/pass-handoff"
MODEL = json.loads((ROOT / "runs/tinker-imitation/concession-risk/intercept-running-ball/forecast.json").read_text())
MODEL = {key: MODEL[key] for key in ("path", "sha256", "confidence")}
SOURCES = ("possession-routes", "pursuit-position", "dribble-pursuit", "box-edge")


def probe(path):
    from football_loop import football, state
    game = load_match(path)
    settings = json.loads((path.parent/"settings.json").read_text())
    fs = game["features"]
    rows = game["decisions"]
    seed = game["seed"]
    name, ids, _ = native_controls(*options(fs))
    variants = {m: dict(game, features=dict(fs, pass_handoff=dict(MODEL, mode=m))) for m in ("early", "receipt")}
    cases = []
    seen = set()
    with simulator_slot():
        env = football.create_environment(env_name=settings["scenario"], representation="raw", other_config_options=dict(
            game_engine_random_seed=seed, episode_number=seed%2, action_set=name,
            render_resolution_x=960, render_resolution_y=540))
        try:
            obs = env.reset()[0]
            for i, row in enumerate(rows):
                for mode, variant in variants.items():
                    fact = situation(variant, i)
                    if not fact or (mode, fact["release"]) in seen:
                        continue
                    seen.add((mode, fact["release"]))
                    assert state(obs, 12, fs) == row["state"]
                    snap = env.get_state()
                    new = state(env.step(ids["switch"])[0][0], 12, fs)
                    env.set_state(snap)
                    end = rows[min(len(rows)-1, i+1)]["state"] if i+1<len(rows) else game["final_state"]
                    target = xy(row["state"]["ball"]) if mode == "receipt" else fact["target"]
                    d = defender_distances(row["state"], target, 0)
                    a, b = new["active"], end["active"]
                    receiver = None
                    goal = False
                    regained = False
                    for after in rows[i:i+81]:
                        z = after["state"]
                        if z["score"] != row["state"]["score"]:
                            goal = z["score"][1] > row["state"]["score"][1]
                            break
                        if z["mode"] != "normal":
                            break
                        team, n = z["possession"]
                        if receiver is None and team >= 0:
                            receiver = [team,n]
                        if team == 0:
                            regained = True
                            break
                    cases.append(dict(seed=seed,tick=i,mode=mode,release=fact["release"],old=fact["current"],
                                      switch=a,ordinary=b,nearest=fact["nearest"],receiver=fact["runner"],
                                      actual=receiver,ordinary_goal=goal,ordinary_regain=regained,
                                      gain=(d[b]-d[a]) if a in d and b in d else None))
                obs = env.step(ids[row["action"]])[0][0]
            assert state(obs, 12, fs) == game["final_state"]
        finally:
            env.close()
    return cases, game["score"][1]


def main():
    OUT.mkdir(exist_ok=True)
    paths = [p for source in SOURCES for p in sorted((OUT.parent/source/"development/hard/usual").glob("match-*.json"))]
    assert len(paths) == len({p.name for p in paths}) == 80
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(probe, paths))
    cases = [case for rs,_ in results for case in rs]
    summary = {}
    for mode in ("early", "receipt"):
        rows = [c for c in cases if c["mode"] == mode]
        stats = Counter()
        for c in rows:
            stats.update(cases=1, verified_runner=c["actual"]==[1,c["receiver"]],
                         changed_control=c["ordinary"]!=c["switch"],selected_nearest=c["switch"]==c["nearest"],
                         closer=c["gain"] is not None and c["gain"]>=2,
                         farther=c["gain"] is not None and c["gain"]<=-2,ordinary_goal=c["ordinary_goal"])
        summary[mode] = stats
    save(OUT/"native-switch.json",dict(fixtures=len(paths),goals_conceded=sum(n for _,n in results),groups=summary,cases=cases))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
