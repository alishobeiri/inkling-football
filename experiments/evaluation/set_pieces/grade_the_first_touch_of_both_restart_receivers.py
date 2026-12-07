"""Locate the gain or loss of ground on either side of a paired free-kick reception."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer
from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from compare_the_first_change_of_pass_recipient import BASE, NAME, OUT as PAIRED, after_pass
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check, read, signature, verified_game
from locate_first_goals_against_the_sprint_player import DELIBERATE
from match_store import save
from play_defensive_context_through_full_time import study
from replay_box_entry_choices import fixtures
from shot_preparation import metres


OUT = PAIRED / "first-touch"


def grade_receipt(states, touches, expected):
    kick = next(e for e in touches if e["kind"] == 0 and e["action"] in DELIBERATE)
    check(kick["team"] == 0 and kick["action"] == 4 and kick["target"] == expected["target"],
          "Did not reproduce the original ground pass")
    score = states[0]["score"]
    live = False
    receipt = None
    for t in range(kick["tick"] + 1, min(len(states), 31)):
        s = states[t]
        if not live and s["mode"] == "free_kick" and s["score"] == score:
            continue
        if s["score"] != score or s["mode"] != "normal":
            break
        live = True
        side, shirt = s["possession"]
        if side >= 0 and [side, shirt] != [0, kick["shirt"]]:
            receipt = t
            break
    control = states[receipt]["possession"] if receipt is not None else None
    check(control == expected["first_control"], "Different first player to control the pass")
    for window in (3, 12):
        check(after_pass(states, touches, window * 10) == expected["windows"][str(window)],
              "Follow-up does not match the full game")
    if not control or control[0] != 0:
        return dict(own_receipt=False)
    n = control[1]
    s = states[receipt]
    pos = metres(s["ours"][n])
    origin = metres(states[kick["tick"]]["ball"])
    rivals = [metres(p) for p, on in zip(s["theirs"], s["theirs_active"]) if on]
    result = dict(own_receipt=True, tick=receipt, shirt=n, forward_metres=pos[0]-origin[0],
                  opponent_metres=min(dist(pos, point) for point in rivals))
    if receipt + 5 >= len(states):
        return result
    # A receiver can pass the ball before the engine assigns control to someone else.
    following = range(receipt+1, receipt+6)
    end = next((i for i in following if states[i]["score"] != score or states[i]["mode"] != "normal"
                or states[i]["possession"][0] >= 0 and states[i]["possession"] != control), receipt+5)
    quick_kick = any(e["team"] == 0 and e["shirt"] == n and e["kind"] == 0 and
                     e["action"] in DELIBERATE and receipt <= e["tick"] < end for e in touches)
    if quick_kick:
        result["response"] = "released"
    elif all(states[i]["possession"] == control and states[i]["score"] == score and
             states[i]["mode"] == "normal" for i in following):
        movement = dist(pos, metres(states[receipt+5]["ours"][n]))
        result["response"] = "carried" if movement >= 1 else "held"
        result["first_half_second_metres"] = movement
    else:
        result["response"] = "control interrupted"
    return result


def inspect(path):
    source = PAIRED / path.name
    pair = read(source)
    if pair["first"] is None:
        return None
    dest = OUT / path.name
    hashes = [signature(source), *pair["sources"]]
    files = [study(n)/n/f'seed-{pair["seed"]}.json' for n in (BASE, NAME)]
    check([signature(f) for f in files] == pair["sources"], "Different paired policies")
    if dest.exists():
        result = read(dest)
        check(result["sources"] == hashes, "Different paired comparison")
        return result
    game = verified_game(path.parent, pair["seed"])
    original = "".join(r["reply"] for r in game["decisions"])
    records = [read(f)["records"][0] for f in files]
    check(all(r["source_sha256"] == signature(path) for r in records), "Different fixture")
    tapes = [controls(r, original) for r in records]
    start = pair["start"]
    check(tapes[0][:pair["first"]] == tapes[1][:pair["first"]], "Different lead-in")
    result = dict(seed=pair["seed"], sources=hashes)
    api = observer()
    from football_loop import state
    with simulator_slot(), TemporaryDirectory() as tmp:
        env, keys, ids = setup(game, path)
        log = Path(tmp) / "contacts"
        try:
            raw = env.reset()[0]
            for key in tapes[0][:start]:
                raw = env.step(ids[keys[key]])[0][0]
            snap, first = env.get_state(), state(raw, game["view"], game["features"])
            for arm, tape in zip(("usual", "selected"), tapes, strict=True):
                env.set_state(snap)
                states = [first]
                check(api.football_audit_open(bytes(log)) == 0, "Could not start contact recording")
                try:
                    for age, key in enumerate(tape[start:start+120]):
                        api.football_audit_step(age)
                        raw = env.step(ids[keys[key]])[0][0]
                        states.append(state(raw, game["view"], game["features"]))
                finally:
                    api.football_audit_open(None)
                result[arm] = grade_receipt(states, physical_log(log.read_text().splitlines()), pair[arm])
        finally:
            env.close()
    save(dest, result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json", dict(code=signature(Path(__file__)), paired=signature(PAIRED/"results.json"),
        method="Use the first changed pass in each public fixture. Verify both kicks, recipients and 3/12-second "
        "attacking outcomes against the full match. At first team control measure progress from the taker and "
        "nearest opponent. At 0.5 seconds count a physical release, one metre of movement with continuous "
        "possession, holding with less movement, or interrupted control. Include opposing and missing receipts "
        "in the original denominator. Report paired differences only where both passes reached a teammate."))
    with ProcessPoolExecutor(2) as pool:
        games = [g for g in pool.map(inspect, fixtures()["public"]) if g]
    check(len(games) == read(PAIRED/"results.json")["changed"], "Missing changed restart")
    report = dict(changed=len(games), arms={})
    for arm in ("usual", "selected"):
        rows = [g[arm] for g in games if g[arm]["own_receipt"]]
        report["arms"][arm] = dict(own_receipts=len(rows), graded=sum("response" in r for r in rows),
            median_forward_m=median(r["forward_metres"] for r in rows), median_space_m=median(r["opponent_metres"] for r in rows),
            **{k:sum(r.get("response")==k for r in rows) for k in ("released", "carried", "held", "control interrupted")})
    both = [g for g in games if all(g[k]["own_receipt"] for k in ("usual","selected"))]
    report["both_reached"] = len(both)
    report["median_change_in_forward_m"] = median(g["selected"]["forward_metres"]-g["usual"]["forward_metres"] for g in both) if both else None
    save(OUT/"results.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
