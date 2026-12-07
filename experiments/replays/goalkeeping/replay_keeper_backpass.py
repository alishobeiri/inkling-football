"""Replay the observed defensive recoveries from their exact pre-kick states."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from action_availability import INDEX
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football, state
from match_store import load_match, save
from player_context import messages_at
from test_keeper_backpass import OUT, SYSTEM
from test_recent_play import config

SOURCE = ROOT / "runs/staged-reliability/medium/20261202T075929313817Z"


def replay(seed, tick, goal):
    game = load_match(SOURCE / f"match-{seed}.json")
    regular, answers = config("effective", "effects")
    regular["features"]["action_availability"] = "duplicate_only"
    cue = dict(regular, features=dict(regular["features"], keeper_backpass=dict(system=SYSTEM)))
    answers[SYSTEM] = json.loads((OUT / "hosted-replies.json").read_text())["answers"]
    rows = game["decisions"]
    assert rows[tick]["reply"] == "h" and rows[goal]["state"]["score"][1] == rows[tick]["state"]["score"][1] + 1
    with simulator_slot(interactive=True):
        env = football.create_environment(env_name=SCENARIO, representation="raw", other_config_options={
            "game_engine_random_seed": seed, "episode_number": seed % 2, "action_set": "default",
            "render_resolution_x": 960, "render_resolution_y": 540})
        try:
            raw = env.reset()[0]
            for row in rows[:tick]:
                raw = env.step(INDEX[row["reply"]])[0][0]
            assert state(raw, 12, game["features"]) == rows[tick]["state"]
            snapshot = env.get_state()
            results = {}
            for variant in ("regular", "one", "cue"):
                env.set_state(snapshot)
                s = rows[tick]["state"]
                owner = s["active"]
                history = rows[tick-7:tick]
                first_other = None
                for offset in range(120):
                    policy = cue if variant == "cue" or (variant == "one" and offset == 0) else regular
                    policy["decisions"] = history + [dict(state=s)]
                    system, observation = messages_at(policy, len(history))
                    button = answers[system["content"]][observation["content"]]
                    if offset == 0:
                        opening = button
                    history = (history + [dict(state=s, reply=button)])[-7:]
                    raw = env.step(INDEX[button])[0][0]
                    s = state(raw, 12, game["features"])
                    if variant == "regular":
                        assert s == rows[tick+offset+1]["state"]
                    if first_other is None:
                        side, number = s["possession"]
                        if s["score"] != rows[tick]["state"]["score"] or s["mode"] != "normal":
                            first_other = dict(event="score or restart", ticks=offset+1)
                        elif side == 1 or side == 0 and number != owner:
                            first_other = dict(team=side, shirt=number, ticks=offset+1)
                results[variant] = dict(opening=opening, final_score=s["score"], first_other=first_other)
        finally:
            env.close()
    return dict(seed=seed, tick=tick, goal_tick=goal, initial_score=rows[tick]["state"]["score"], outcomes=results)


if __name__ == "__main__":
    results = [replay(529011280, 1020, 1053), replay(763211557, 2489, 2502)]
    save(OUT / "two-own-goal-branches.json", dict(horizon_ticks=120, examples=results))
    print(results, flush=True)
