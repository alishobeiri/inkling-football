"""Freeze ordinary Hard finishing opportunities and measure each displayed native button."""
from math import atan2, degrees, dist
from pathlib import Path
from random import Random
import sys

from hard_evals import DEVELOPMENT, ROOT, TRIALS, check, read, signature, verified_game
from match_store import save
from pass_release_routes import route
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from tactical_context import direction

PACK = TRIALS / "finishing-pack-v1"
TASK = "shoot, carry or pass"
SYSTEM = ("You control @ and attack the right goal. Choose the button that gives our team the best "
          "chance of scoring this attack. Distances are in metres. A direction both moves and aims." + MENU_SUFFIX)


def situation(game, tick):
    rows = game["decisions"]
    state = rows[tick]["state"]
    n = state["active"]
    usual = rows[tick]["reply"]
    if not n or state["mode"] != "normal" or state["possession"] != [0,n] or state["ball"][2] > .55:
        return
    if usual not in tuple("123456789ps") or any(
        row["state"]["active"] == n and row["reply"] in "phls" for row in rows[max(0,tick-6):tick]
    ):
        return
    x,y = ball = metres(state["ball"])
    goal = (54.4, 0)
    distance = dist(ball,goal)
    heading = held_key(state)
    if not (8 <= distance <= 26 and x < 53 and abs(y) <= 20 and heading is not None):
        return
    options = {"s", usual, direction(goal,ball)}
    outlet = route(state, heading, "p")
    if outlet and outlet["shirt"] and not outlet["offside"] and outlet["lane"] >= 1.2 and outlet["room"] >= 1.2:
        options.add("p")
    labels = {}
    for key in sorted(options):
        if key == "p" and outlet:
            warning = ", offside risk" if outlet["offside"] else ""
            labels[key] = (f"p=short pass. Likely #{outlet['shirt']}, {outlet['gain']:+.0f} m upfield, "
                           f"{outlet['lane']:.1f} m lane clearance and {outlet['room']:.1f} m at receipt{warning}")
        elif key == "s":
            labels[key] = "s=shoot on this touch"
        elif key == "5":
            labels[key] = "5=keep current movement"
        else:
            labels[key] = f"{key}={KEY_TO_ACTION[key].replace('_',' ')}"
    keeper = metres(state["theirs"][0])
    rivals = [metres(p) for j,(p,on) in enumerate(zip(state["theirs"],state["theirs_active"])) if j and on]
    nearest = min(dist(ball,p) for p in rivals)
    # Width of the goalmouth seen from the ball. The central lane excludes the keeper.
    aperture = degrees(atan2(3.66-y,54.4-x)-atan2(-3.66-y,54.4-x))
    ux,uy = (54.4-x)/distance,-y/distance
    blocks = [abs((px-x)*uy-(py-y)*ux) for px,py in rivals if 0 < (px-x)*ux+(py-y)*uy < distance]
    screen = f"Nearest outfielder to the shot line {min(blocks):.1f} m" if blocks else "No outfielder between ball and goal"
    def side(offset):
        return f"{abs(offset):.1f} m {'below' if offset>0 else 'above'} centre" if abs(offset)>.05 else "central"
    intro = (f"@ #{n} has the ball {distance:.1f} m from goal, {side(y)}, aiming {KEY_TO_ACTION[heading].replace('_',' ')}. "
             f"The posts span {aperture:.0f} degrees. Keeper {54.4-keeper[0]:.1f} m off the line, {side(keeper[1])}. "
             f"Nearest outfielder {nearest:.1f} m. {screen}. ")
    return dict(tick=tick, options=list(labels), observation=intro+" | ".join(labels.values()))


def cases(game):
    ticks = list(range(0,len(game["decisions"])-79))
    Random(game["seed"] + 670442).shuffle(ticks)
    for tick in ticks:
        case = situation(game,tick)
        if case is not None:
            yield tick,TASK,"","",case
            return


def outcome(states, initial):
    received = lost = False
    for s in states:
        if s["mode"] != "normal" or s["score"] != initial["score"]:
            break
        side,shirt = s["possession"]
        if side == 1:
            lost = True
            break
        if side == 0 and shirt != initial["active"]:
            received = True
    return dict(goals_for=states[-1]["score"][0]-initial["score"][0],
                goals_against=states[-1]["score"][1]-initial["score"][1],
                teammate_received_before_loss=int(received), opponents_gained_in_open_play=int(lost))


def build():
    from compare_clean_defenses import frozen_json
    from qualify_unranked_defender_options import OUT as archived
    from test_counterattack_outlet_context import run_phase
    check(read(archived/"design.json")["screen"] == DEVELOPMENT, "Expected the public Hard fixture set")
    PACK.mkdir(exist_ok=True,parents=True)
    frozen_json(PACK/"fixtures.json",dict(seeds=DEVELOPMENT,selection="Uniform seeded order of eligible ticks. "
                "First qualifying open-play attack per match, no recent kick request by the controlled player. "
                "Replay every displayed first button and let the original hosted player control the next 79 ticks."))
    folders = [archived/f"screen-{i}/current" for i in (1,2)]
    records = run_phase("native",folders,str(Path(__file__).resolve()),PACK)
    index = {r["seed"]:r for r in records}
    check(len(index)==len(records),"Expected at most one case per fixture")
    inputs, outcomes = [], {}
    for seeds, folder in zip(DEVELOPMENT,folders,strict=True):
        for seed in seeds:
            game = verified_game(folder,seed)
            opening = next(cases(game),None)
            check((seed in index) == (opening is not None), "The frozen opportunity changed")
            if opening is None:
                continue
            tick,_,_,_,case = opening
            r = index[seed]
            buttons = case["options"]
            usual = game["decisions"][tick]["reply"]
            check(tick==r["tick"] and r["choices"]["usual"]==usual and set(buttons)==set(r["arms"]), "Inconsistent menu")
            check(all(len(a["buttons"])==80 and a["buttons"][0]==k and a["end"] for k,a in r["arms"].items()),
                  "Incomplete native branch")
            check(r["arms"][usual]["buttons"]=="".join(row["reply"] for row in game["decisions"][tick:tick+80]),
                  "Reference branch differs from full game")
            key = f"finish-{seed}-{tick}"
            inputs.append(dict(id=key,task=TASK,system=SYSTEM,observation=case["observation"],
                               buttons=buttons,seed=seed,tick=tick))
            outcomes[key] = dict(usual=usual,source=str((PACK/"native"/f"seed-{seed}.json").relative_to(ROOT)),
                                 outcomes={k:a["outcomes"] for k,a in r["arms"].items()})
    check(len(inputs)>=20,"Fewer than twenty distinct public Hard matches had a finishing opportunity")
    frozen_json(PACK/"situations.json",inputs)
    frozen_json(PACK/"outcomes.json",outcomes)
    frozen_json(PACK/"manifest.json",{n:signature(PACK/(n+".json")) for n in ("situations","outcomes")})
    print(f"{len(inputs)} Hard fixtures, {sum(len(c['buttons']) for c in inputs)} verified native continuations",flush=True)


if __name__ == "__main__":
    sys.path.insert(0,str(ROOT/".deps"))
    if sys.argv[1:2] == ["--engine"]:
        from replay_outlet_options_on_fresh_games import replay_menus
        replay_menus(Path(sys.argv[2]),sys.argv[3],PACK,cases,(),outcome,
                     diagnostic_buttons=lambda tag:{k:k for k in tag["options"]})
    else:
        build()
