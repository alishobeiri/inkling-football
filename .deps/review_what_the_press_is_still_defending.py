"""Ask Inkling whether the original pressing assignment still exists at the scheduled review."""
from math import dist

from close_an_unopposed_central_run import HOLD, NAMES
from outlet_pass_intent import pair
from press_only_with_a_reachable_defender import reconsider as reachable_press
from sampling_protocol import BALANCED_SUFFIX
from shot_preparation import M, metres


GUIDE = ("You defend the left goal. Your press is already held and stays on until released. "
         "If the original runner still threatens goal and a defender can challenge him, maintaining the press "
         "can help. If we won the ball or their runner passed, decide whether there is a new immediate threat. "
         "Releasing uses this input and allows the defender to return to his line. Keeping pressure lets "
         "you play the listed movement or ball action now. Choose one numbered plan." + BALANCED_SUFFIX)


def reconsider(game, t, key, choose):
    held = game.get("central_run_press", {}).copy()
    usual = reachable_press(game, t, key, choose)
    events = game.get("unopposed_run_choices", [])
    if not held or not events or events[-1]["tick"] != t or events[-1]["stage"] != "review":
        return usual
    event = events[-1]
    start = next(e for e in reversed(events) if e["tick"] == held["start"] and e["stage"] == "first")
    s = game["decisions"][t]["state"]
    side, shirt = s["possession"]
    ball = metres(s["ball"])
    marker = s["active"] if held["button"] == "c" else start["other"]
    actor = f"@ #{marker}" if held["button"] == "c" else f"teammate press originally requested near #{marker}"
    possession = "the ball is loose" if side < 0 else f'{"our" if side == 0 else "their"} #{shirt} has the ball'
    gain = ball[0] - metres(game["decisions"][held["start"]]["state"]["ball"])[0]
    text = (f'The press began {(t-held["start"])/10:.1f} s ago against their #{start["carrier"]}. '
            f'Now {possession}, play is {s["mode"]}. The ball is {ball[0]+M:.0f} m from our line, '
            f'{gain:+.0f} m farther from our goal than at the start. {actor} is '
            f'{dist(metres(s["ours"][marker]),ball):.1f} m from the ball. ')
    release = HOLD[held["button"]][1]
    original = event["original"]
    continue_plan = f'play {NAMES[original].replace("_"," ")} while leaving pressure on'
    votes = []
    for stop, keep in (("1","2"),("2","1")):
        answer = choose(pair(GUIDE, text+f'{stop}=release the press now | {keep}={continue_plan}'))
        votes.append({stop:release,keep:original}[answer])
    picked = votes[0] if votes[0] == votes[1] else usual
    game.setdefault("press_release_reviews", []).append(dict(tick=t,start=start["tick"],original=usual,key=picked,
        plan_input=original,votes=votes,possession=s["possession"],mode=s["mode"],carrier=start["carrier"]))
    event["key"] = picked
    if picked == release:
        game.pop("central_run_press", None)
    else:
        game["central_run_press"] = dict(held,review=t+4,possession=s["possession"],active=s["active"],mode=s["mode"])
    return picked
