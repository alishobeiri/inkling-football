"""Measure when a directional pass to the named onside teammate actually reaches that teammate."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes
import json
import sqlite3
import sys

from build_referee_touch_observer import OUT as TOUCH_LIB
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from match_store import load_match, save
from passing_targets import held_key
from phase_controls import keys_for, native_controls, options
from progressive_onside_outlet import follow
from sampling_protocol import policy_id
from test_progressive_onside_outlet import OUT as PARENT, first, paths, plan

OUT = PARENT / "delivery-mechanics"
MECHANICS = ("tap_then_aim", "aim_then_tap", "settle_then_tap")


def kick_button(mode, age, aim, aligned):
    if mode == "tap_then_aim":
        wait = 0
    elif mode == "aim_then_tap":
        wait = 0 if aligned else 1
    else:
        wait = 2 if aligned else 4
    return "p" if age == wait else aim


def trace(job):
    path, stage, events, logged = job
    dest = OUT / stage / path.name
    if dest.exists():
        return json.loads(dest.read_text())
    lib = TOUCH_LIB.with_name("referee-pass-observer")
    sys.path.insert(0, str(lib))
    import _gameplayfootball
    assert Path(_gameplayfootball.__file__).resolve() == lib / "_gameplayfootball.so"
    from football_loop import football, state
    from protect_lead_pass import decide
    api = ctypes.CDLL(_gameplayfootball.__file__)
    api.football_audit_open.argtypes = [ctypes.c_char_p]
    api.football_audit_step.argtypes = [ctypes.c_int]
    g = load_match(path)
    rows, fs = g["decisions"], g["features"]
    aset, ids, _ = native_controls(*options(fs))
    keys = keys_for(*options(fs))
    cp = (path.parent / "sampler-checkpoint.txt").read_text().strip()
    cache = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro", uri=True)

    @lru_cache(maxsize=2048)
    def ask(system, text):
        item = cache.execute("SELECT result FROM decisions WHERE policy=? AND observation=?", (policy_id(cp, system), text)).fetchone()
        assert item, "The hosted branch should already have a recorded decision"
        return json.loads(item[0])["key"]

    def pick(pair):
        return ask(pair[0]["content"], pair[1]["content"])

    scenario = json.loads((path.parent / "settings.json").read_text())["scenario"]
    outcomes = []
    with TemporaryDirectory() as tmp, simulator_slot():
        log = Path(tmp) / "contacts"
        env = football.create_environment(env_name=scenario, representation="raw", other_config_options=dict(
            action_set=aset, game_engine_random_seed=g["seed"], episode_number=g["seed"]%2,
            render_resolution_x=960, render_resolution_y=540))
        try:
            raw = env.reset()[0]
            for i in range(max(events) + 1):
                if i in events:
                    event = events[i]
                    snap = env.get_state()
                    initial = rows[i]["state"]
                    assert state(raw, 12, fs) == initial
                    passer = initial["active"]
                    aim, receiver = event["outlet"]["aim"], event["outlet"]["shirt"]
                    results = {}
                    modes = ["usual", *MECHANICS] + (["hosted"] if i in logged else [])
                    for mode in modes:
                        env.set_state(snap)
                        assert api.football_audit_open(bytes(log)) == 0
                        s = initial
                        history = rows[:i].copy() if mode == "hosted" else None
                        outcome, who = "unresolved", None
                        buttons = []
                        for j in range(i, min(i+65, len(rows))):
                            if mode == "usual":
                                k = rows[j]["reply"]
                            elif mode == "hosted":
                                history.append(dict(frame=j,state=s))
                                k = decide(dict(g,decisions=history),j,pick)
                                if j == i:
                                    assert k == rows[i]["reply"]
                                    k = first(history,j,k,event,ask)
                                elif j <= i+8:
                                    k = follow(history,i,j,k,event,ask)
                                history[-1].update(reply=k,action=keys[k])
                            elif s["possession"] == [0,passer] and s["active"] == passer:
                                k = kick_button(mode,j-i,aim,held_key(initial)==aim)
                            else:
                                k = "5"
                            buttons.append(k)
                            api.football_audit_step(j)
                            s = state(env.step(ids[keys[k]])[0][0],12,fs)
                            if mode == "usual":
                                assert s == (rows[j+1]["state"] if j+1 < len(rows) else g["final_state"])
                            if s["score"] != initial["score"]:
                                outcome = "goal" if s["score"][0] > initial["score"][0] else "conceded"
                                break
                            if s["mode"] != "normal":
                                outcome = "stoppage"
                                break
                            side, who = s["possession"]
                            if side == 1:
                                outcome = "opponent"
                                break
                            if side == 0 and who != passer:
                                outcome = "completed"
                                break
                        api.football_audit_open(None)
                        touches = [line.split() for line in log.read_text().splitlines()]
                        kicks = [t for t in touches if t[0]=="P" and t[3:5]==["0",str(passer)]]
                        # A simultaneous native offside flag can be superseded by an earlier foul.
                        if outcome=="stoppage" and any(t[0]=="W" and t[3]=="0" and int(t[1])==j for t in touches):
                            outcome="offside"
                        data=dict(first=outcome,receiver=who if outcome=="completed" else None,
                                  buttons=buttons, native_kick=None)
                        if kicks:
                            t=kicks[0]
                            data["native_kick"]=dict(ticks_to_contact=int(t[1])-i,
                                action={"4":"p","5":"l","6":"h"}[t[5]],
                                initial_target=int(t[6]), refined=int(t[7]), release_target=int(t[8]))
                        if mode in ("usual","hosted") and i in logged:
                            recorded=logged[i]["usual" if mode=="usual" else "outlet"]
                            assert buttons[:8]==recorded["buttons"][:len(buttons[:8])]
                            assert outcome==recorded["first"][0] or outcome=="unresolved", (g["seed"],i,mode,outcome,recorded["first"])
                        results[mode]=data
                    outcomes.append(dict(seed=g["seed"], tick=i, receiver=receiver, runner=event["runner"],
                                         aligned=held_key(initial)==aim, outcomes=results))
                    env.set_state(snap)
                raw = env.step(ids[rows[i]["action"]])[0][0]
        finally:
            api.football_audit_open(None)
            env.close()
            cache.close()
    save(dest,outcomes)
    return outcomes


def run(stage):
    (OUT / stage).mkdir(exist_ok=True, parents=True)
    frozen_json(OUT/"design.json", dict(method="From each identical native state compare actual play with three diagnostic button sequences for the named progressive onside option. Tap short pass then turn; turn for one tick then tap; or settle on the heading for four ticks before tapping (two when already aligned). Each uses exactly one short-pass press. Keep that aim while the original passer has control, then idle. Count actual executed kicks, shirts selected at contact and subsequent controlled receptions. Replay the real hosted alternatives where available and validate the saved first outcome and buttons. The scripted alternatives test mechanical feasibility only. Check the initial two groups and independently assess the same protocols on official and test_new without changing them."))
    events = plan(stage)
    replay = PARENT/(stage+".json")
    seen = json.loads(replay.read_text())["events"] if replay.exists() else []
    jobs = []
    for p in paths(stage):
        seed = int(p.stem[6:])
        es = {e["tick"]:e for e in events if e["seed"]==seed}
        if es:
            logged = {r["event"]["tick"]:r["outcomes"] for r in seen if r["event"]["seed"]==seed}
            jobs.append((p,stage,es,logged))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for group in pool.map(trace,jobs) for r in group]
    assert len(rows)==len(events)
    totals = {}
    for r in rows:
        for mode,a in r["outcomes"].items():
            c = totals.setdefault(mode,Counter())
            c[a["first"]]+=1
            c["received_as_named"]+=a["receiver"]==r["receiver"]
            k=a["native_kick"]
            if k:
                c["kicks"]+=1
                c["short_kicks"]+=k["action"]=="p"
                c["aimed_as_named"]+=k["release_target"]==r["receiver"]
                c["aimed_at_long_runner"]+=k["release_target"]==r["runner"]
    save(OUT/(stage+".json"),dict(positions=len(rows),counts=totals,events=rows))
    print(stage,len(rows),totals,flush=True)


if __name__=="__main__":
    for stage in sys.argv[1:]:
        run(stage)
