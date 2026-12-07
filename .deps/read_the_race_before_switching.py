"""Show Inkling which outfielders are already on course to meet a loose ball."""
from math import dist

from outlet_pass_intent import pair
from phase_controls import keys_for
from running_ball import ball_at
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from shot_preparation import M, metres


SYSTEM=("You defend the left goal in single-player football. You control @. A loose ball has gone past you. "
        "Your teammates continue running under computer control. If a teammate is already on course to win it, "
        "leaving him to finish the interception preserves his run. If their attacker is on course to win it, "
        "taking over a nearby defender could help you contest the ball or cover the goal. The switch button "
        "asks the game to choose the defender. The flight and runs below assume nobody changes direction. "
        "Choose one numbered plan for this input."+BALANCED_SUFFIX)
NAMES=keys_for(True,True,True)


def race(s, side):
    # Use the same horizontal flight estimate for every player and record both time and separation.
    candidates=[]
    for tick in range(1,9):
        ball=tuple(v*M for v in ball_at(s,tick))
        for j,on in enumerate(s[side+"_active"]):
            if not on or j==0 or side=="ours" and j==s["active"]:
                continue
            gap=dist(projected(s,side,j,tick),ball)
            candidates.append((tick,gap,j))
    in_reach=[r for r in candidates if r[1]<=1.5]
    return min(in_reach) if in_reach else min(candidates,key=lambda r:(r[1],r[0],r[2]))


def describe(s,cue):
    ours=race(s,"ours")
    theirs=race(s,"theirs")
    def line(r):
        t,gap,j=r
        kind="comes within" if gap<=1.5 else "closest projected approach"
        return f'#{j}, {kind} {gap:.1f} m at {t/10:.1f} s'
    return (f'@ #{s["active"]} is {cue["gap"]:.1f} m from the ball. Nearest teammate now #{cue["shirt"]}, '
            f'{cue["near"]:.1f} m away. The ball is {M+metres(s["ball"])[0]:.1f} m from our goal line, '
            f'height {s["ball"][2]:.1f} m. Projected teammate {line(ours)}. Projected opponent {line(theirs)}. ')


def choose_switch(s,cue,key,choose):
    text=describe(s,cue)
    usual=f'leave the defenders on their runs and play {NAMES[key].replace("_"," ")} with @'
    change="request the nearest suitable defender and take control of his run"
    votes=[]
    for keep,switch in (("1","2"),("2","1")):
        response=choose(pair(SYSTEM,text+f'{keep}={usual} | {switch}={change}'))
        votes.append({keep:key,switch:"w"}[response])
    return ("w" if votes==["w","w"] else key),votes
