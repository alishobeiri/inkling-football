"""Matched native replays and full medium games for a close defender's first action."""
import json
import os
import shutil
import sqlite3
import sys
from functools import lru_cache
from pathlib import Path
from random import Random

from box_receiver_handoff import CHALLENGE_SYSTEM, FORECAST_SYSTEM, PRESS_SYSTEM, SYSTEM, choice, opportunity
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from compare_regain_first_headings import OUT as PRIOR, player as previous, run
from evaluate_inkling import DecisionCache, simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from sampling_protocol import policy_id

OUT = PRIOR / "box-receiver-handoff"
FORECAST = os.environ.get("BOX_SWITCH_FORECAST") == "1"
if FORECAST:
    OUT = OUT / "forecast-and-deliberate"
SEEDS = {"development": list(range(17805, 17825)), "confirmation": list(range(17825, 17845))}
MODES = ("usual", "switch", "pressure")
HORIZON = 150


def player(mode):
    base = previous("space")
    if mode == "usual":
        return base
    target = OUT / "players" / mode
    target.mkdir(exist_ok=True, parents=True)
    features = json.loads((base / "features.json").read_text())
    cfg = features["passing_target_comparison"]
    cfg["box_handoff"] = "forecast_"+mode if FORECAST else mode
    if FORECAST:
        cfg["box_switch_model"] = {k:features["reachable_handoff"][k] for k in ("path","sha256")}
    frozen_json(target / "features.json", features)
    for name in ("sampler-checkpoint.txt", "tactics.txt"):
        if not (target / name).exists():
            shutil.copyfile(base / name, target / name)
        assert (target / name).read_bytes() == (base / name).read_bytes()
    return target


def source_paths():
    return [path for stage in SEEDS for path in sorted((PRIOR / stage / "space").glob("match-*.json"))]


def design():
    OUT.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        player(mode)
    frozen_json(OUT / "design.json", dict(seeds=SEEDS, sources=list(map(str,source_paths())),
        switch_prompt=FORECAST_SYSTEM if FORECAST else SYSTEM,
        pressure_prompt=CHALLENGE_SYSTEM if FORECAST else PRESS_SYSTEM, horizon=HORIZON, method=
        "On the 40 archived development and confirmation medium games, select one eligible opponent reception "
        "per game uniformly among spells using only pre-action geometry. Restore the native state in three "
        "arms. Offer the same switch in both experimental arms. In the pressure arm let Inkling choose "
        "pressure as the next native button if the new defender can reach the same carrier. Verify a changed "
        "shirt and pressure in the game engine on consecutive ticks before running the full-match comparison. "
        "Measure in-play ball recovery within 10 seconds, with stops and no regains charged 10 seconds, "
        "and goals through 15 seconds. Compare full-match wins, goals and clean wins on identical new medium "
        "seeds. Advance only on a gain in clean wins or fewer goals conceded with no fewer wins or clean wins, "
        "no extra concessions and at least 90 percent of usual scoring. Repeat on 20 new seeds before "
        "official qualification. Require 20/20 official clean medium wins before hard."
        + (" Use the existing native-shirt forecast. Offer a switch only if the closer player has estimated "
           "selection probability at least 0.65. Both arms use the same deliberative switch prompt." if FORECAST else "")))


def opening(game):
    rows = game["decisions"]
    spells = []
    last_tick, last_carrier = -100, None
    for i in range(1, len(rows) - HORIZON):
        event = opportunity(rows, i)
        if event and FORECAST:
            selected=choice(rows,i,rows[i].get("target_comparison",{}).get("original",rows[i]["reply"]),
                            "forecast_switch",game["features"]["reachable_handoff"])
            if not selected:
                continue
        if event:
            if i - last_tick > 6 or last_carrier != event[0]:
                spells.append(i)
            last_tick, last_carrier = i, event[0]
    return Random(18391 + game["seed"]).choice(spells) if spells else None


def engine(path):
    from football_loop import state
    from passing_target_comparison import decide
    game = load_match(path)
    rows = game["decisions"]
    i = opening(game)
    dest = OUT / "replays" / path.name.replace("match-", "seed-")
    if i is None:
        save(dest, {"records": []})
        return
    configs = {m: json.loads((player(m) / "features.json").read_text()) for m in MODES}
    native = dict(game, features=configs["pressure"])
    checkpoint = (path.parent / "sampler-checkpoint.txt").read_text().strip()
    db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro", uri=True)

    @lru_cache(maxsize=4096)
    def lookup(system, observation):
        hit = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                         (policy_id(checkpoint, system), observation)).fetchone()
        if hit:
            return json.loads(hit[0])["key"]
        print(json.dumps([system, observation]), flush=True)
        return json.loads(input())

    def choose(messages):
        return lookup(messages[0]["content"], messages[1]["content"])

    arms = {}
    with simulator_slot():
        env, buttons, ids = setup(native, path)
        try:
            raw = env.reset()[0]
            for row in rows[:i]:
                raw = env.step(ids[row["action"]])[0][0]
            initial = state(raw, 12, native["features"])
            assert initial == rows[i]["state"]
            snapshot = env.get_state()
            for mode in MODES:
                trial, _, _ = setup(native, path)
                try:
                    trial.reset()
                    trial.set_state(snapshot)
                    s = initial
                    hist = list(rows[:i])
                    keys, trace, checks = [], [], {}
                    regain = None
                    stopped = False
                    for age in range(HORIZON):
                        j = i + age
                        hist.append(dict(frame=j, state=s))
                        if mode == "usual":
                            assert s == rows[j]["state"]
                            key = rows[j]["reply"]
                        else:
                            key = decide(dict(game, features=configs[mode], decisions=hist), j, choose)
                        row = hist[-1]
                        row.update(reply=key, action=buttons[key])
                        tag = row.get("target_comparison", {})
                        keys.append(key)
                        raw = trial.step(ids[buttons[key]])[0][0]
                        after = state(raw, 12, native["features"])
                        if age < 2 or "box_handoff" in tag:
                            trace.append(dict(age=age, key=key, before=s["active"], after=after["active"],
                                pressed="pressure" in after["sticky"], tag=tag.get("box_handoff"),
                                helper=tag.get("helper"), carrier=s["possession"][1]))
                        if after["mode"] != "normal" or after["score"] != initial["score"]:
                            stopped = True
                        if age < 100 and not stopped and regain is None and after["possession"][0] == 0:
                            regain = age+1
                        if age+1 in (1,2,20,100,HORIZON):
                            checks[str(age+1)] = state_hash(after)
                        s = after
                    arms[mode] = dict(buttons="".join(keys), trace=trace, checks=checks, regain=regain,
                        goals=[s["score"][k]-initial["score"][k] for k in (0,1)])
                finally:
                    trial.close()
            switch = arms["switch"]
            pressure = arms["pressure"]
            assert switch["trace"][0] == pressure["trace"][0]
            assert switch["checks"]["1"] == pressure["checks"]["1"]
            # Independent native executions from kickoff validate saved keys and consecutive action effects.
            for mode, arm in arms.items():
                env.set_state(snapshot)
                for age,key in enumerate(arm["buttons"], start=1):
                    raw = env.step(ids[buttons[key]])[0][0]
                    if str(age) in arm["checks"]:
                        assert state_hash(state(raw,12,native["features"])) == arm["checks"][str(age)]
        finally:
            env.close()
            db.close()
    save(dest, dict(records=[dict(seed=game["seed"], tick=i, arms=arms)]))


def recovery(rows):
    successes = [r for r in rows if r is not None]
    return dict(regained=len(successes), n=len(rows), capped_mean_s=round(sum(x if x is not None else 100 for x in rows) / (10*len(rows)), 2) if rows else None)


def probe():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    paths = source_paths()
    cache = DecisionCache(CACHE, "", (paths[0].parent / "sampler-checkpoint.txt").read_text().strip())
    try:
        cases = collect(paths, "replays", cache, OUT, __file__)
    finally:
        cache.db.close()
    transfers, pressed = [], []
    for case in cases:
        t, nxt = case["arms"]["pressure"]["trace"][:2]
        if t["key"] == "w" and t["before"] != t["after"]:
            transfers.append(t["after"] == t["helper"])
            if nxt["key"] == "c":
                assert nxt["age"] == t["age"]+1 and nxt["before"] == t["after"] and nxt["tag"] == "first" and nxt["pressed"]
                pressed.append(case)
    stats = {m: dict(all_receptions=recovery([r["arms"][m]["regain"] for r in cases]),
                     matched_first_press=recovery([r["arms"][m]["regain"] for r in pressed]),
                     goals=[sum(r["arms"][m]["goals"][j] for r in cases) for j in (0,1)]) for m in MODES}
    report = dict(games=len(paths), eligible=len(cases), switch_requests=sum(r["arms"]["switch"]["buttons"][0]=="w" for r in cases),
        switches=len(transfers), intended_helper=sum(transfers), first_presses=len(pressed), stats=stats,
        example={k:pressed[0][k] for k in ("seed","tick")} if pressed else None)
    save(OUT / "probe.json", report)
    print(json.dumps(report), flush=True)
    return report


def main():
    design()
    report=probe()
    if sys.argv[1]=="probe" or not report["first_presses"]:
        return
    best=run("development", MODES, OUT, SEEDS, player)
    if best and run("confirmation", ("usual",best), OUT, SEEDS, player):
        from qualify_defensive_trials import qualification
        from qualify_inkling import twenty_clean_wins
        folder,medium=qualification(OUT/"confirmation"/best,"medium")
        save(OUT/"qualification.json",dict(path=str(folder),result=medium))
        if medium["passed"] and twenty_clean_wins(medium["scores"]):
            folder,hard=qualification(folder,"hard")
            save(OUT/"hard-qualification.json",dict(path=str(folder),result=hard))


if __name__ == "__main__":
    if sys.argv[1] == "--engine":
        engine(Path(sys.argv[2]))
    else:
        main()
