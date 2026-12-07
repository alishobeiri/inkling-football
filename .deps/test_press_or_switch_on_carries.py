"""Test whether two examples help Inkling choose who challenges the carrier."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from compare_outcomes_for_box_carries import report
from defend_the_ball_carrier_at_the_box import opening
from defensive_switch import SWITCH_RULES
from hard_box_cover_evals import lane_cover
from hard_danger_receipt_evals import WINDOW
from hard_evals import check, read, signature, verified_game
from match_store import save
from phase_controls import keys_for
from pressure_controls import PRESSURE_RULES
from replay_box_entry_choices import OUT as NATIVE, fixtures
from sampling_protocol import BALANCED_SUFFIX
from shot_preparation import M, metres
from test_counterattack_outlet_context import cached_player


OUT = NATIVE / "press-or-switch"
EXAMPLES = [(111163210, 887), (290793289, 207)]
BASE = ("You control the outfielder marked @. Choose who should defend the carrier approaching our penalty "
        "area. A switch lets the game assign the next defender. Pressing sends @ toward the ball. In these "
        "five-second comparisons the press is released after 0.4 seconds. " + PRESSURE_RULES + " " + SWITCH_RULES)
ARMS = ("usual", "controlled_press", "switch")


def position(s):
    carrier = s["possession"][1]
    shirt = s["active"]
    rival = metres(s["theirs"][carrier])
    me = metres(s["ours"][shirt])
    gap, other = min((dist(metres(p), rival), n) for n, p in enumerate(s["ours"])
                     if n and n != shirt and s["ours_active"][n])
    return (f'Their #{carrier} is {M+rival[0]:.1f} m from our goal line and {abs(rival[1]):.1f} m from centre. '
            f'@ #{shirt} is {dist(me, rival):.1f} m away and {"goal-side" if me[0] < rival[0] else "upfield"}. '
            f'The nearest other outfielder is #{other}, {gap:.1f} m away. Shot lane cover: {lane_cover(s,carrier)}.')


def examples(paths):
    training = {int(p.stem[6:]):p for p in paths}
    lines = []
    for seed, tick in EXAMPLES:
        row = verified_game(training[seed].parent, seed)["decisions"][tick]
        replay = read(NATIVE / "train" / training[seed].name)
        check(replay["hashes"]["match"] == signature(training[seed]), "Training replay source changed")
        episode, = [e for e in replay["events"] if e["tick"] == tick]
        outcomes = []
        for arm, name in zip(ARMS, ("current action", "press with @", "switch"), strict=True):
            r = episode["arms"][arm]
            outcome = "conceded" if r["conceded"] else "kept the clean sheet"
            if r["regain"] is not None:
                outcome += f' and recovered in {r["regain"]/10:.1f} s'
            outcomes.append(f'{name}: {outcome}')
        lines.append(position(row["state"]) + " " + ". ".join(outcomes) + ".")
    return "\nExamples from two earlier matches:\n" + "\n".join(lines)


def predictions(path, group, cache, systems):
    dest = OUT / group / path.name
    if dest.exists():
        check(read(dest)["trace_sha256"] == signature(path), "Frozen predictions refer to another trace")
        return
    game = verified_game(path.parent, int(path.stem[6:]))
    memory = {}
    results = []
    for tick, row in enumerate(game["decisions"][:len(game["decisions"])-WINDOW+1]):
        state = row["state"]
        if not opening(memory, tick, state):
            continue
        usual = row["reply"]
        buttons = dict(usual=usual, controlled_press="c", switch="w")
        labels = {"usual": "continue " + keys_for(True, True)[usual].replace("_", " "),
                  "controlled_press": "press the carrier with @", "switch": "switch defender"}
        menu = {}
        for arm, button in buttons.items():
            menu.setdefault(button, arm)
        observation = position(state) + " " + " | ".join(f'{b}={labels[a]}' for b, a in menu.items())
        picks = {name:menu[cache.choose(observation, prompt)] for name,prompt in systems.items()}
        results.append(dict(tick=tick, usual=usual, picks=picks))
    save(dest, dict(trace_sha256=signature(path), seed=game["seed"], cases=results))


def score(group, paths):
    cases, picks = [], {"plain":[], "examples":[]}
    for path in paths:
        guesses, outcomes = read(OUT/group/path.name), read(NATIVE/group/path.name)
        check(outcomes["hashes"]["match"] == guesses["trace_sha256"], "Different start trace")
        for entry, answer in zip(guesses["cases"], outcomes["events"], strict=True):
            check(entry["tick"] == answer["tick"] and entry["usual"] == answer["buttons"]["usual"], "Different starting decision")
            cases.append(answer)
            for name, arm in entry["picks"].items():
                picks[name].append(arm)
    results = {}
    for name, choices in picks.items():
        split = {}
        for e, arm in zip(cases, choices, strict=True):
            v = e["arms"]
            p, w = (v[n]["conceded"] for n in ("controlled_press", "switch"))
            if p != w:
                better = "switch" if p else "controlled_press"
                c = split.setdefault(better, Counter())
                c.update(positions=1, chose_safer_button=int(e["buttons"][arm] == e["buttons"][better]),
                         kept_clean_sheet=int(not v[arm]["conceded"]))
        results[name] = dict(**report(cases, choices), press_vs_switch=split)
    return results


def main():
    paths = fixtures()
    demo = examples(paths["train"])
    systems = dict(plain=BASE+BALANCED_SUFFIX, examples=BASE+demo+BALANCED_SUFFIX)
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(examples=EXAMPLES, systems=systems, evaluator=signature(Path(__file__)),
                fixture_manifest=signature(NATIVE/"design.json"), cue=signature(Path(opening.__code__.co_filename)),
                method="Freeze both prompts before grading. Choose among the same controls at all prospective warnings. "
                       "Compare five-second goals and recoveries on 40 public and 60 separate archived matches."))
    for group in ("public","archived"):
        (OUT/group).mkdir(exist_ok=True)
        cache = cached_player(paths[group][0].parent)
        try:
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(lambda path: predictions(path,group,cache,systems), paths[group]))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        print(group, "predictions saved", flush=True)
    results = {}
    for group in ("public","archived"):
        while not all((NATIVE/group/path.name).is_file() for path in paths[group]):
            sleep(30)
        results[group] = score(group, paths[group])
        save(OUT/"results.json", results)
        print(group, results[group], flush=True)


if __name__ == "__main__":
    main()
