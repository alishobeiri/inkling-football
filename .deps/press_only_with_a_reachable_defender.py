"""Keep Inkling's pressure decision when its chosen defender is in reach of the carrier."""
from close_an_unopposed_central_run import GUIDE,HOLD,opening,reconsider as review
from outlet_pass_intent import pair
from reassess_speed_after_braking import reconsider as speed
from score_pressing_when_the_challenge_is_reachable import reachable


def offer(memory,t,previous,s,usual):
    cue=opening(memory,t,previous,s,usual)
    if cue:
        key={"controlled":"c","teammate":"b"}.get(reachable(s,cue))
        if key:
            return cue,key


def reconsider(game,t,usual,choose):
    rows=game["decisions"]
    s=rows[t]["state"]
    held=game.get("central_run_press")
    if held:
        if HOLD[held["button"]][0] in s["sticky"]:
            return review(game,t,usual,choose)
        del game["central_run_press"]
    original=speed(game,t,usual,choose)
    found=t and offer(game.setdefault("central_run_memory",{}),t,rows[t-1]["state"],s,original)
    if not found:
        return original
    cue,allowed=found
    picked=choose(pair(GUIDE,cue["menu"]))
    if picked not in (original,"c","b"):
        raise ValueError("Unexpected first-defender choice")
    key=picked if picked==allowed else original
    if key==allowed:
        game["central_run_press"]=dict(button=key,start=t,review=t+4,possession=s["possession"],
                                       mode=s["mode"],active=s["active"])
    game.setdefault("unopposed_run_choices",[]).append(dict(stage="first",tick=t,original=original,key=key,
        requested=picked,reachable=allowed,active=cue["active"],other=cue["other"],carrier=cue["carrier"]))
    return key
