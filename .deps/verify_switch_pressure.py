"""Replay a recorded successful switch before applying Pressure to the newly controlled defender."""
from evaluate_inkling import simulator_slot
from match_store import load_match, save
from phase_controls import keys_for, native_controls, options
from player_context import messages_at
from sampling_protocol import displayed_keys
from switch_followup import transferred
from test_restart_flight import ROOT, SCENARIO

PARENT = ROOT/"runs/staged-reliability/medium/20261202T133156587343Z"
OUT = ROOT/"runs/tinker-imitation/concession-risk/turnover-first-steps/held-sprint-handoff/first-pressure"
CONFIRM = OUT.parent/"target-distance/confirmation/reach"
PILOT = 1241648917


def replay():
    from football_loop import football, state
    OUT.mkdir(exist_ok=True)
    g = load_match(PARENT/f"match-{PILOT}.json")
    rows = g["decisions"]
    fs = dict(g["features"], switch_followup="pressure")
    assert fs["reachable_handoff"]["mode"] == "reach"
    g["features"] = fs
    name, ids, _ = native_controls(*options(fs))
    keys = keys_for(*options(fs))
    i = next(t for t in range(1,len(rows)-3) if transferred(rows,t))
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO, representation="raw", other_config_options=dict(
            game_engine_random_seed=PILOT, episode_number=PILOT%2, action_set=name,
            render_resolution_x=960, render_resolution_y=540))
        try:
            raw = env.reset()[0]
            for r in rows[:i]:
                assert state(raw,12,fs) == r["state"]
                raw = env.step(ids[r["action"]])[0][0]
            before = state(raw,12,fs)
            assert before == rows[i]["state"] and "pressure" not in before["sticky"]
            original = rows[i-1]["state"]["active"]
            assert before["active"] != original
            control = env.get_state()
            normal = env.step(ids[rows[i]["action"]])[0][0]
            assert state(normal,12,fs) == rows[i+1]["state"]
            env.set_state(control)
            decisions = rows[:i]+[dict(frame=i,state=before)]
            pilot = dict(g, decisions=decisions)
            press, = displayed_keys(messages_at(pilot,i)[-1]["content"], keys)
            assert press == "c" and keys[press] == "pressure"
            raw = env.step(ids[keys[press]])[0][0]
            after = state(raw,12,fs)
            assert "pressure" in after["sticky"] and after["active"] == before["active"]
            decisions[-1].update(reply=press,action=keys[press])
            decisions.append(dict(frame=i+1,state=after))
            release, = displayed_keys(messages_at(pilot,i+1)[-1]["content"], keys)
            assert release == "C" and keys[release] == "release_pressure"
            raw = env.step(ids[keys[release]])[0][0]
            final = state(raw,12,fs)
            assert "pressure" not in final["sticky"]
        finally:
            env.close()
    report = dict(seed=PILOT, switch_frame=i-1, switch_action=rows[i-1]["action"], previous_shirt=original,
                  first_frame=i, new_shirt=before["active"], first_action=keys[press], pressure_before=False,
                  pressure_after="pressure" in after["sticky"], active_after_pressure=after["active"],
                  release_frame=i+1, released="pressure" not in final["sticky"], baseline_action=rows[i]["action"],
                  pressure_in_control="pressure" in state(normal,12,fs)["sticky"])
    save(OUT/"native-pilot.json",report)
    print(report,flush=True)


if __name__ == "__main__":
    replay()
