"""Freeze the goal-defense decisions so another prompt can be scored without running a match."""
from math import hypot
from defensive_switch import SWITCH_RULES
from hard_danger_receipt_evals import WINDOW, openings
from hard_evals import TRIALS, check, read, signature, verified_game
from hard_receiver_defense_evals import marking
from match_store import save
from phase_controls import keys_for
from pressure_controls import PRESSURE_RULES
from sampling_protocol import MENU_SUFFIX
from shot_preparation import M, metres


STUDY = TRIALS/"protect-clean-lead-v1"
PACK = STUDY/"danger-receipts/replay-pack"
TASK = "defending a central reception"
SYSTEM = ("You defend the left goal as @. Another opponent has received centrally. Protect the clean sheet. "
          "Choose the next native input. In this five-second drill a press is released after 0.4 seconds. "
          "Subsequent inputs follow the original sequence. " + PRESSURE_RULES + " " + SWITCH_RULES + MENU_SUFFIX)


def observation(state, usual, detailed):
    receiver = state["possession"][1]
    x, y = metres(state["ball"])
    m = marking(state, receiver)
    text = (f'{state["score"][0]}–{state["score"][1]}. Their #{receiver} receives {hypot(M+x,y):.0f} m from our '
            f'goal. You control @ #{state["active"]}. ')
    if detailed:
        lane = "covered" if m["screened"] else "open"
        text += (f'@ is {m["controlled_metres"]:.1f} m from the receiver. Our nearest outfielder is '
                 f'#{m["nearest_outfielder"]}, {m["nearest_metres"]:.1f} m away. The shooting lane is {lane}. ')
    controls = keys_for(True, True)
    descriptions = {usual:controls[usual].replace("_"," "), "w":"switch defender",
                    "c":"press the carrier with @ for 0.4 s", "b":"call a teammate to press for 0.4 s"}
    return text + " | ".join(f"{k}={description}" for k, description in descriptions.items())


def write_frozen(path, value):
    if path.exists():
        check(read(path)==value, f"Frozen receipt pack changed at {path}")
    else:
        save(path, value)


def build():
    source = STUDY/"danger-receipts/challenger"
    expected = read(source/"summary.json")["groups"]["all"]["receipts"]
    cases, plain, answers = [], {}, {}
    for i, block in enumerate(read(STUDY/"design.json")["screen"], 1):
        for seed in block:
            folder = STUDY/f"screen-{i}/challenger"
            game = verified_game(folder, seed)
            rows = game["decisions"]
            states = [r["state"] for r in rows] + [game["final_state"]]
            label = source/f"match-{seed}.json"
            record = read(label)
            check(record["hashes"]["source"] == signature(folder/label.name), "Different native match")
            ticks = [t for t in openings(states) if t + WINDOW < len(states)]
            check(ticks == [e["tick"] for e in record["events"]], "Different list of opportunities")
            for tick, event in zip(ticks, record["events"], strict=True):
                state = states[tick]
                usual = rows[tick]["reply"]
                ident = f"{seed}-{tick}"
                mappings = {usual:"usual", "w":"switch", "c":"controlled_press", "b":"teammate_press"}
                check(event["arms"][mappings[usual]] == event["arms"]["usual"], "Duplicate label differs")
                cases.append(dict(id=ident, seed=seed, tick=tick, task=TASK, system=SYSTEM,
                                  buttons=sorted(mappings), observation=observation(state,usual,True)))
                plain[ident] = observation(state,usual,False)
                values = {}
                for key, arm in mappings.items():
                    v = event["arms"][arm]
                    values[key] = dict(goals_against=int(v["conceded"]), goals_for=int(v["scored"]),
                                       stable_regain_5s=int(v["regain"] is not None))
                answers[ident] = dict(usual=usual, outcomes=values)
    check(len(cases) == len(answers) == expected and expected > 0, "Incomplete receipt exam")
    PACK.mkdir(parents=True,exist_ok=True)
    for name, obj in (("situations",cases),("outcomes",answers),("plain-observations",plain)):
        write_frozen(PACK/(name+".json"), obj)
    write_frozen(PACK/"manifest.json",{n:signature(PACK/(n+".json")) for n in ("situations","outcomes","plain-observations")})

