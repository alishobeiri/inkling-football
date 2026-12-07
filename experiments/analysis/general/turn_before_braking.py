"""Compare braking now with first executing the defender's requested change of direction."""
from collections import Counter
from pathlib import Path

from brake_before_the_shot import COOLDOWN, offer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import metrics
from hard_evals import TRIALS, check, read, signature, verified_game
from learn_when_to_keep_defensive_run import FIXTURES
from match_store import save
from passing_targets import held_key
from short_pass_projection import UNIT


OUT = TRIALS / "defender-trailing-ball-v1" / "turn-before-braking"
WINDOW = 50


def openings(rows):
    last = -COOLDOWN
    for t in range(len(rows) - WINDOW + 1):
        row, following = rows[t:t+2]
        s, direction = row["state"], row["reply"]
        if s["score"][1]:
            break
        if t - last < COOLDOWN or offer(s, direction) is None or held_key(s) == direction:
            continue
        last = t
        next_state = following["state"]
        can_brake = (s["active"] == next_state["active"] and next_state["mode"] == "normal"
                     and next_state["score"] == s["score"] and next_state["possession"][0] != 0
                     and "sprint" in next_state["sticky"] and held_key(next_state) == direction
                     and following["reply"] == direction)
        yield t, can_brake


def play(path):
    from football_loop import state
    dest = OUT / "matches" / path.name
    stamps = dict(source=signature(path), script=signature(Path(__file__)), trigger=signature(Path(offer.__code__.co_filename)))
    if dest.is_file():
        result = read(dest)
        check(result["hashes"] == stamps, "Different speed test or match")
        return result
    game = verified_game(path.parent, int(path.stem[6:]))
    rows = game["decisions"]
    opportunities = dict(openings(rows))
    cases = []
    if opportunities:
        fs, view = game["features"], game["view"]
        with simulator_slot():
            env, keys, ids = setup(game, path)
            try:
                raw = env.reset()[0]
                for t in range(max(opportunities) + 1):
                    if t in opportunities:
                        s = rows[t]["state"]
                        check(state(raw,view,fs) == s, "Different original defensive position")
                        snap = env.get_state()
                        original = [r["reply"] for r in rows[t:t+WINDOW]]
                        original_states = [r["state"] for r in rows[t+1:t+WINDOW+1]]
                        if len(original_states) < WINDOW:
                            original_states.append(game["final_state"])
                        arms = {}
                        for name, timing, button in (("usual",0,None), ("idle_now",0,"5"), ("brake_now",0,"R"),
                                                     ("turn_then_idle",1,"5"), ("turn_then_brake",1,"R")):
                            buttons = original.copy()
                            if button and (timing == 0 or opportunities[t]):
                                buttons[timing] = button
                            if buttons == original and "usual" in arms:
                                arms[name] = arms["usual"]
                                continue
                            runs = []
                            for _ in range(2 if button else 1):
                                env.set_state(snap)
                                runs.append([state(env.step(ids[keys[k]])[0][0],view,fs) for k in buttons])
                            check(runs[-1] == (runs[0] if button else original_states), "Different replay")
                            if button == "R":
                                check("sprint" not in runs[-1][timing]["sticky"], "Sprint stayed enabled")
                            arms[name] = metrics(s, runs[-1])
                        env.set_state(snap)
                        old, new = held_key(s), original[0]
                        dot = sum(x*y for x,y in zip(UNIT[old], UNIT[new]))
                        cases.append(dict(tick=t, old_direction=old, new_direction=new,
                                          turn_degrees=45 if dot>.5 else 90 if dot>-.5 else 135 if dot>-.95 else 180,
                                          followup_eligible=opportunities[t], arms=arms))
                    raw = env.step(ids[rows[t]["action"]])[0][0]
            finally:
                env.close()
    result = dict(seed=game["seed"], hashes=stamps, cases=cases)
    save(dest, result)
    return result


def main():
    fixtures = [Path(p) for p in read(FIXTURES)["fixtures"]["tune"]]
    check(len(fixtures) == len({p.stem for p in fixtures}) == 20, "Expected twenty distinct development games")
    (OUT/"matches").mkdir(parents=True, exist_ok=True)
    frozen_json(OUT/"design.json", dict(fixtures=list(map(str,fixtures)), window=WINDOW,
        method="At a defensive sprint duel where the planned direction differs from the held one, compare "
               "immediate release or idle with executing the turn and choosing release or idle one tick later. "
               "The later input applies only if the same outfielder is still sprinting, defending in open play "
               "and intends to keep the new heading. Otherwise continue ordinary play. Include safe duels and "
               "count all eligible opening turns. Replay every other button from the original sequence."))
    cases = [c for p in fixtures for c in play(p)["cases"]]
    totals = {}
    for name in ("usual", "idle_now", "brake_now", "turn_then_idle", "turn_then_brake"):
        count = Counter()
        for c in cases:
            base, choice = c["arms"]["usual"], c["arms"][name]
            count.update(scored=int(choice["scored"]), conceded=int(choice["conceded"]),
                         prevented=int(base["conceded"] and not choice["conceded"]),
                         introduced=int(choice["conceded"] and not base["conceded"]),
                         regains=int(choice["regain"] is not None))
        totals[name] = count
    result = dict(matches=len(fixtures), turns=len(cases), followup_eligible=sum(c["followup_eligible"] for c in cases), arms=totals)
    save(OUT/"results.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
