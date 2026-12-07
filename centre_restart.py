"""Describe the opposing centre restart and the first defender's route into the duel."""
from math import dist, hypot

from concession_risk import messages as ranked
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from tactical_context import direction,xy

GUIDE=("Our goal is left. Their team is restarting from the centre. You control @. Read their "
       "first touch. Challenge from the goal side if you can reach it; staying inside can force "
       "the ball carrier to take the longer route. Choose one displayed button.")


def start(rows,i):
    s=rows[i]["state"]
    if (s["mode"] not in ("normal","kickoff") or s["possession"][0]==0 or
            abs(s["ball"][0])>.15 or abs(s["ball"][1])>.10):
        return None
    for j in range(i,max(-1,i-17),-1):
        z=rows[j]["state"]
        if s["score"]!=z["score"] or z["possession"][0]==0 or z["mode"] not in ("normal","kickoff"):
            return None
        if z["ball"][:2]==[0.,0.] and z["ball_direction"][:2]==[0.,0.] and z["possession"][0]==-1:
            if j>0 and rows[j-1]["state"]["ball"][:2]==[0.,0.] and rows[j-1]["state"]["score"]==z["score"]:
                continue
            # Native restarts often already have mode "normal". Anchor at the reset of the
            # ball to the centre, which follows a score or the initial formation.
            if j>5 and not any(rows[t]["state"]["score"]!=z["score"] for t in range(max(0,j-5),j)):
                return None
            near=[min(hypot(*xy(p))*54.4 for p,on in zip(z[team],z[team+"_active"]) if on) for team in ("ours","theirs")]
            if near[1]+.4<near[0]:
                return j
            return None
    return None


def briefing(game,i):
    rows=game["decisions"]
    j=start(rows,i)
    if j is None:
        return None
    s=rows[i]["state"];n=s["active"]
    if not n or n!=rows[j]["state"]["active"]:
        return None
    ball=xy(s["ball"]);me=xy(s["ours"][n]);velocity=xy(s["ours_direction"][n])
    gap=dist(ball,me)*54.4
    if gap>8:
        return None
    moving=s["possession"][0]==1
    if s["possession"][0]<0 and hypot(*xy(s["ball_direction"]))*54.4>.7:
        return None
    carrier=xy(s["theirs_direction"][s["possession"][1]]) if moving else (0.,0.)
    mode=game["features"]["centre_restart"]["approach"]
    if mode=="contest":
        target=(ball[0]+carrier[0]*2,ball[1]+carrier[1]*2)
        desc="close the first touch directly"
    else:
        target=(ball[0]+carrier[0]*3-.035,ball[1]+carrier[1]*3)
        desc="stay between the carrier and our goal"
    predicted=(me[0]+velocity[0],me[1]+velocity[1])
    turn=direction(target,predicted)
    if mode=="delay" and dist(target,predicted)*54.4<.9:
        turn="x" if held_key(s) else "5"
    elif turn=="5":
        return None
    base=ranked(game,i)[-1]["content"].split("preference is ")[1][0]
    if turn==base:
        return None
    phrase=("Their restart taker is carrying from the centre." if moving else
            "Their restart taker is over the centre spot.")
    return (f"{phrase} @ is the first defender. {base}={KEY_TO_ACTION[base].replace('_',' ')} | "
            f"{turn}={KEY_TO_ACTION[turn].replace('_',' ')} to {desc}",(base,turn))


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["centre_restart"]["system"]),dict(role="user",content=cue[0])]
