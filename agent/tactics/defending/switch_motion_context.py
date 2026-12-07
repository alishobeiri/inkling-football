"""Show whether the intended midfielder is already recovering while the defender is considering a switch."""
from math import hypot
from midfield_screen import METRES,shape
from passing_targets import held_key
from single_player_switch import messages as target_messages,switch_window
from tactical_context import xy


def recovery(s,n,f):
    bx,by=f["ball"];line=f["line"]
    tx=max(line+.02,min(line+.16,bx-.07));ty=by*(1+tx)/max(.10,1+bx)
    x,y=xy(s["ours"][n]);vx,vy=xy(s["ours_direction"][n])
    gap=METRES*hypot(tx-x,ty-y)
    if gap<1.5:
        return "already in the screening lane"
    gain=gap-METRES*hypot(tx-x-3*vx,ty-y-3*vy)
    if gain>.18:
        return "already running toward the screening lane"
    if gain<-.18:
        return "running away from the screening lane"
    return "making little progress toward the screening lane"


def messages(game,index):
    base=target_messages(game,index)
    if base is None:return None
    fs=game["features"];cfg=fs["targeted_switch"];rr=game["decisions"];s=rr[index]["state"]
    dest,_,_=switch_window(s,rr[max(0,index-cfg.get("memory_ticks",35)):index],cfg)
    moving=recovery(s,dest,shape(s))
    key=held_key(s)
    controls=(f"@ is holding direction {key}." if key else "No movement direction is held.")
    controls+=" Sprint is on." if "sprint" in s["sticky"] else " Sprint is off."
    text=f"Midfielder #{dest} is {moving}. {controls} "+base[-1]["content"]
    return [base[0],dict(role="user",content=text)]
