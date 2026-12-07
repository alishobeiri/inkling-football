"""Fork archived native games when a beaten defender has a closer teammate covering goal."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist

from probe_pass_handoff import ROOT, SOURCES
import defensive_switch
from evaluate_inkling import simulator_slot
from match_store import load_match, save
from opponent_receiver import probabilities, weights
from phase_controls import native_controls, options
from player_context import messages_at
from switch_forecast import encode
from tactical_context import xy

OUT = ROOT / "runs/hard-development/beaten-defender"
WINDOW = 50


def chance(game, tick):
    rows = game["decisions"]
    s = rows[tick]["state"]
    a = s["active"]
    ball = xy(s["ball"])
    if (not a or s["mode"] != "normal" or s["possession"][0] != 1 or ball[0] > -.30
            or xy(s["ours"][a])[0] < ball[0] + .025):
        return None
    message = defensive_switch.messages(game, tick)[-1]["content"]
    if "w=request a switch to another defender" not in message or "w=" in messages_at(game, tick)[-1]["content"]:
        return None
    cfg = game["features"]["reachable_handoff"]
    xs, mask = encode(s, rows[max(0, tick-12):tick])
    odds = probabilities(xs, mask, weights(cfg["path"], cfg["sha256"]))
    predicted = int(odds.argmax())
    point = xy(s["ours"][predicted])
    advantage = 54.4 * (dist(xy(s["ours"][a]), ball) - dist(point, ball))
    likely = (predicted not in (0, a) and odds[predicted] >= .72 and point[0] <= ball[0]
              and advantage >= 2 and dist(point, ball) * 54.4 <= 9)
    return dict(expected=predicted, likely=bool(likely))


def play(path):
    from football_loop import football, state
    game = load_match(path)
    rows, seed, fs = game["decisions"], game["seed"], game["features"]
    scenario = json.loads((path.parent / "settings.json").read_text())["scenario"]
    assert scenario == "11_vs_11_hard_stochastic"
    name, ids, _ = native_controls(*options(fs))
    cases = []
    next_allowed = 0
    with simulator_slot():
        env = football.create_environment(env_name=scenario, representation="raw",
            other_config_options=dict(game_engine_random_seed=seed, episode_number=seed % 2,
                                      action_set=name, render_resolution_x=960, render_resolution_y=540))
        try:
            raw = env.reset()[0]
            for i, row in enumerate(rows):
                cue = chance(game, i) if next_allowed <= i < len(rows)-WINDOW else None
                if cue is not None:
                    s = row["state"]
                    assert state(raw, 12, fs) == s
                    snap = env.get_state()
                    events = {}
                    for mode in ("usual", "switch"):
                        env.set_state(snap)
                        recovered = None
                        first = None
                        for age in range(WINDOW):
                            act = "switch" if mode == "switch" and not age else rows[i+age]["action"]
                            batch, _, done, _ = env.step(ids[act])
                            assert not done
                            after = batch[0]
                            if age == 0:
                                first = state(after, 12, fs)
                            if (recovered is None and after["game_mode"] == 0
                                    and list(after["score"]) == s["score"] and after["ball_owned_team"] == 0):
                                recovered = age + 1
                        if mode == "usual":
                            assert state(after, 12, fs) == rows[i+WINDOW]["state"]
                        shirt = first["active"]
                        ball, point = xy(first["ball"]), xy(first["ours"][shirt])
                        events[mode] = dict(shirt=shirt, gap=round(54.4*dist(ball, point), 3),
                                            goal_side=point[0] <= ball[0], regain=recovered,
                                            conceded=int(after["score"][1])-s["score"][1])
                    cases.append(dict(seed=seed, tick=i, **cue, events=events))
                    env.set_state(snap)
                    next_allowed = i + WINDOW
                raw = env.step(ids[row["action"]])[0][0]
            assert state(raw, 12, fs) == game["final_state"]
        finally:
            env.close()
    return cases


def summarize(rows):
    total = Counter()
    for row in rows:
        u, w = (row["events"][k] for k in ("usual", "switch"))
        total.update(cases=1, predicted=row["expected"]==w["shirt"], changed=w["shirt"]!=u["shirt"],
                     closer=w["gap"]+2 <= u["gap"], farther=w["gap"] >= u["gap"]+2,
                     usual_goal_side=u["goal_side"], switch_goal_side=w["goal_side"],
                     usual_regained=u["regain"] is not None, switch_regained=w["regain"] is not None,
                     usual_conceded=u["conceded"], switch_conceded=w["conceded"])
    return total


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for stage, sources in (("development", SOURCES[:2]), ("reserved", SOURCES[2:])):
        paths = [p for source in sources for p in sorted((OUT.parent/source/"development/hard/usual").glob("match-*.json"))]
        assert len(paths) == len({p.name for p in paths}) == 40
        with ProcessPoolExecutor(max_workers=3) as pool:
            rows = [row for batch in pool.map(play, paths) for row in batch]
        groups = dict(all=summarize(rows), forecast=summarize([r for r in rows if r["likely"]]))
        results[stage] = dict(fixtures=len(paths), groups=groups, cases=rows)
        save(OUT/(stage+"-native.json"), results[stage])
        print(stage, groups, flush=True)


if __name__ == "__main__":
    main()
