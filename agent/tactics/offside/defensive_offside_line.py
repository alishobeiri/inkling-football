"""Read the runner kept onside by a single deep defender before the opponent plays the pass."""
from math import dist, hypot

from concession_risk import messages as ranked_messages
from passing_targets import held_key
from player_context import ACTION_KEYS, KEY_TO_ACTION
from tactical_context import direction, xy

SCALE=54.4
GUIDE=("You control @, defending the goal on the left. Offside is judged when their teammate plays the ball. "
       "If @ alone is keeping a runner onside, check the carrier and the rest of our line before stepping up. "
       "Keep covering if the carrier can run through or if the pass has already left. Choose one listed button.")


def read(s):
    side,carrier=s["possession"]
    if side!=1 or not carrier or s["mode"]!="normal" or s["ball"][0]>.23:
        return None
    line=sorted((p[0],i) for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on)
    if len(line)<4 or line[0][1]!=0:
        return None
    (back,deep),(next_x,partner)=line[1:3]
    gap=(next_x-back)*SCALE
    if gap<2.5 or back>-.12 or s["ball"][0]<back+.085:
        return None
    ball=xy(s["ball"])
    back_xy=xy(s["ours"][deep])
    candidates=[]
    for i,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])):
        if not i or not on or i==carrier:
            continue
        rx,ry=xy(p)
        if not back+.008<rx<min(0,next_x-.015,ball[0]-.06):
            continue
        if abs(ry)*SCALE>25 or dist((rx,ry),ball)*SCALE>33:
            continue
        candidates.append((dist(ball,(rx,ry))*SCALE+.25*abs(ry)*SCALE,i,rx,ry))
    if not candidates:
        return None
    _,n,rx,ry=min(candidates)
    helper=min(dist(ball,xy(p))*SCALE for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and i not in (0,deep))
    return dict(deep=deep,partner=partner,runner=n,carrier=carrier,gap=gap,
                step=(rx-back)*SCALE,helper=helper,carrier_gap=dist(ball,back_xy)*SCALE,
                width=(ry-back_xy[1])*SCALE,runner_depth=(1+rx)*SCALE,next_x=next_x)


def briefing(game,i):
    s=game["decisions"][i]["state"]
    # Offer the step only if it is @ holding the line back and another player can confront the carrier.
    if not s["active"] or s["possession"][0]!=1:
        return None
    info=read(s)
    if not info or info["deep"]!=s["active"] or info["helper"]>8 or info["carrier_gap"]<6:
        return None
    cfg=game["features"]["defensive_offside_line"]
    if cfg["mode"]=="near" and (info["step"]>3.5 or info["helper"]>5):
        return None
    base=ranked_messages(game,i)[1]["content"].split("preference is ")[1][0]
    if base=="6" or held_key(s)=="6" and base in ("5","r"):
        return None
    labels={base:KEY_TO_ACTION[base].replace("_"," "),"6":"step up toward the defensive line"}
    keys=tuple(k for k in ACTION_KEYS if k in labels)
    step="under 2 m" if info["step"]<=2 else "2–4 m" if info["step"]<=4 else "over 4 m"
    helper="within 4 m" if info["helper"]<=4 else "4–8 m away"
    cue=(f"@ alone keeps an opponent onside. The runner is {step} upfield of you, behind our other backs. "
         f"Their carrier still has the ball. A teammate is {helper} from the carrier. ")
    return cue+" | ".join(f"{k}={labels[k]}" for k in keys),keys


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["defensive_offside_line"]["system"]),
                dict(role="user",content=cue[0])]
