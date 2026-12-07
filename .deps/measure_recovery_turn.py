"""Measure turning and releasing sprint from exactly the same turnover before changing the policy."""
from concurrent.futures import ProcessPoolExecutor
from math import hypot
from pathlib import Path
from statistics import mean, median
import sys

from audit_turnover_steps import OUT, bearing_velocity, events, metres
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football, state
from match_store import load_match, save
from phase_controls import keys_for, native_controls, options
from tactical_context import direction, xy

METHODS = ("recorded", "turn", "turn_then_ease", "ease_then_turn", "release_then_turn")
ROOT = Path(__file__).resolve().parents[1]
DEST = OUT / "sprint-and-turn"


def measure(path):
    game = load_match(path)
    fs, rows, seed = game["features"], game["decisions"], game["seed"]
    starts = {c["tick"]: c for c in events(game)
              if 1 <= c["gap"] <= 20 and c["momentum"] < -.05 and
              "sprint" in rows[c["tick"]]["state"]["sticky"] and c["tick"]+8 < len(rows)}
    if not starts:
        return []
    action_set, ids, _ = native_controls(*options(fs))
    buttons = {k: ids[name] for k, name in keys_for(*options(fs)).items()}
    result = []
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO, representation="raw", other_config_options=dict(
            game_engine_random_seed=seed, episode_number=seed%2, action_set=action_set,
            render_resolution_x=960, render_resolution_y=540))
        try:
            obs = env.reset()[0]
            for tick, row in enumerate(rows[:max(starts)+1]):
                if tick in starts:
                    s = row["state"]
                    assert state(obs,12,fs) == s
                    n = s["active"]
                    ball = metres(s["ball"])
                    start = metres(s["ours"][n])
                    aim = direction(xy(s["ball"]), xy(s["ours"][n]))
                    plans = {"recorded": [r["reply"] for r in rows[tick:tick+8]],
                             "turn": [aim], "turn_then_ease": [aim,"R"],
                             "ease_then_turn": ["R",aim], "release_then_turn": ["x",aim]}
                    snap = env.get_state()
                    outcomes = {}
                    for name, plan in plans.items():
                        env.set_state(snap)
                        radial = []
                        first_turn = None
                        first_regain = None
                        for j in range(8):
                            key = plan[j] if j < len(plan) else "5"
                            new = env.step(buttons[key])[0][0]
                            st = state(new,12,fs)
                            if name == "recorded":
                                assert st == rows[tick+j+1]["state"]
                            if st["score"] != s["score"] or st["mode"] != "normal":
                                break
                            if st["possession"][0] == 0 and first_regain is None:
                                first_regain = j+1
                            if st["active"] != n:
                                break
                            now = metres(st["ours"][n])
                            speed = metres(st["ours_direction"][n])
                            radial.append(bearing_velocity(start,ball,(now[0]-start[0],now[1]-start[1])))
                            if first_turn is None and bearing_velocity(start,ball,speed) > .05:
                                first_turn = j+1
                        outcomes[name] = dict(radial=radial, first_turn=first_turn, regain=first_regain)
                    env.set_state(snap)
                    result.append(dict(seed=seed, tick=tick, shirt=n, gap=starts[tick]["gap"], aim=aim,
                                       closer_help=starts[tick]["support_gap"] < starts[tick]["gap"], outcomes=outcomes))
                obs = env.step(buttons[row["reply"]])[0][0]
        finally:
            env.close()
    return result


def main():
    paths = [p for arg in sys.argv[1:] for p in Path(arg).glob("match-*.json")]
    if not paths or len({p.name for p in paths}) != len(paths):
        raise ValueError("Supply full game folders with disjoint seeds")
    with ProcessPoolExecutor(max_workers=4) as pool:
        cases = [c for group in pool.map(measure, paths) for c in group]
    comparison = {}
    for horizon in (3,8):
        paired = [c for c in cases if all(len(v["radial"]) >= horizon for v in c["outcomes"].values())]
        metrics = {}
        for method in METHODS:
            radial = [c["outcomes"][method]["radial"][horizon-1] for c in paired]
            metrics[method] = dict(away=sum(x < -.25 for x in radial),
                                   mean_m=round(mean(radial),3) if radial else None,
                                   median_m=round(median(radial),3) if radial else None)
        comparison[horizon] = dict(same_shirt_in_all=len(paired), metrics=metrics)
    DEST.mkdir(exist_ok=True)
    save(DEST / "measurement.json", dict(games=len(paths), opportunities=len(cases),
        definition="Controlled outfielder already moving away from the turnover spot with sprint held, within 1–20 m. "
        "Each branch starts at the identical native state. Variants steer at the original ball position and then "
        "hold the controls steady. Positive displacement means movement toward that spot. This measures control "
        "response, not match performance.", comparison=comparison, cases=cases))
    print(len(paths),len(cases),comparison,flush=True)


if __name__ == "__main__":
    main()
