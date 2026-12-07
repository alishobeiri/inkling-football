"""Identify the covering midfielder before a single-player defensive switch."""
from math import hypot

from midfield_screen import BACK, MIDFIELD, METRES, shape
from passing_targets import held_key
from player_context import ACTION_KEYS, ROLES
from tactical_context import direction, xy

GUIDE = ("Stay goal-side and keep our back line together. @ is the single player you control. "
         "When a covering midfielder can protect the space ahead of the backs, you may ask the game "
         "to switch. Read who actually got control. If you still need the named midfielder, you may "
         "try again when w appears. If you already have useful cover or must confront a shooter, "
         "defend with the current player. Each reply is one native key.")


def target_midfielder(s):
    f = shape(s)
    if f is None or f["role"] not in BACK:
        return None
    bx, by = f["ball"]
    if bx < f["line"]+.045 or not 3<f["distance"]<22 or f["closest_mid_distance"]>14:
        return None
    # The midfielder has to be able to get between the ball and our centre-backs.
    # Prefer an inside route. Distance to the carrier alone can favour a wide player.
    sx = max(f["line"]+.02,min(f["line"]+.16,bx-.07))
    sy = by*(1+sx)/max(.10,1+bx)
    options = []
    for i,(role,on) in enumerate(zip(s["ours_roles"],s["ours_active"])):
        if not on or role not in MIDFIELD:
            continue
        x,y = xy(s["ours"][i])
        u,v = xy(s["ours_direction"][i])
        distance = METRES*hypot(x-bx,y-by)
        to_screen = METRES*hypot(x+3*u-sx,y+3*v-sy)
        if distance<16 and to_screen<16:
            cost=.65*to_screen+.35*distance
            options.append((cost,i))
    if not options:
        return None
    return min(options)[1]


def switch_window(s,history,cfg):
    """Keep the initially requested shirt across changes of the active player."""
    if s["mode"]!="normal" or s["possession"][0]!=1 or not s["active"]:
        return None
    phase=[]
    for row in reversed(history):
        old=row["state"]
        if (old["score"]!=s["score"] or old["mode"]!="normal" or old["possession"][0]==0):
            break
        phase.append(row)
    phase.reverse()
    taps=[i for i,r in enumerate(phase) if r.get("reply")=="w"]
    if not taps:
        target=target_midfielder(s)
        return (target,"start",[]) if target is not None else None
    first=phase[taps[0]]["state"]
    target=target_midfielder(first)
    if target is None or not s["ours_active"][target]:
        return None
    age=first["steps_left"]-s["steps_left"]
    chain=[r["state"]["active"] for r in phase[taps[0]:]]+[s["active"]]
    if target in chain:
        if s["active"]==target and chain.index(target)==len(chain)-1 and age<=cfg["window"]:
            return target,"arrived",chain
        return None
    if age>=cfg["window"] or len(taps)>=cfg["max_taps"]:
        return None
    since=phase[taps[-1]]["state"]["steps_left"]-s["steps_left"]
    if since<cfg["spacing"]:
        return None
    bx,by=xy(s["ball"]);tx,ty=xy(s["ours"][target])
    if METRES*hypot(tx-bx,ty-by)>20 or METRES*hypot(1+bx,by)<14:
        return None
    if cfg.get("wait_on_cycle") and len(taps)>1:
        # One unchanged press can still be followed by a successful second press.
        # Once a shirt is revisited, defend with it until the play moves or a teammate changes the angle.
        for j in reversed(taps):
            past=phase[j]["state"]
            if past["active"]!=s["active"] or past["possession"]!=s["possession"]:
                continue
            ox,oy=xy(past["ball"]);px,py=xy(past["ours"][target])
            relative_shift=METRES*hypot((tx-bx)-(px-ox),(ty-by)-(py-oy))
            if METRES*hypot(bx-ox,by-oy)<2.5 and relative_shift<2.5:
                return None
            break
    return target,"retry",chain


def messages(game,index):
    cfg=game["features"]["targeted_switch"]
    rows=game["decisions"];s=rows[index]["state"]
    # Keep the whole attempt through its cooldown. Begin a new attempt from a fresh state.
    win=switch_window(s,rows[max(0,index-cfg.get("memory_ticks",35)):index],cfg)
    if win is None:
        return None
    target,phase,chain=win
    f=shape(s)
    if f is None:
        return None
    bx,by=f["ball"];mx,my=f["me"];line=f["line"]
    active=s["active"];role=s["ours_roles"][active];ux,uy=xy(s["ours_direction"][active])
    origin=(mx+2*ux,my+2*uy)
    tx=max(line+.02,min(line+.16,bx-.07)) if role in MIDFIELD else min(line,bx-.055)
    ty=by*(1+tx)/max(.10,1+bx)
    if role in BACK:
        # Cover the inside corridor while staying connected to the other defenders.
        ty=max(my-.12,min(my+.12,ty))
    cover=direction((tx,ty),origin) if METRES*hypot(tx-mx,ty-my)>1.5 else "5"
    if cover=="5" and held_key(s):
        cover="x"
    close=direction(f["ball"],origin)
    opts={close:["close the carrier"]}
    opts.setdefault(cover,[]).append("screen the central lane" if role in MIDFIELD else "cover goal-side")
    nickname=f"#{target} {ROLES[s['ours_roles'][target]]}"
    if phase!="arrived":
        opts["w"]=["try another switch" if phase=="retry" else "request a switch"]
    if phase=="start":
        note=f"Covering midfielder {nickname} is within reach."
    elif phase=="arrived":
        note=f"Switch reached the intended midfielder {nickname}."
    else:
        path=[n for i,n in enumerate(chain) if i==0 or n!=chain[i-1]]
        visited=" to ".join(f"#{n}" for n in path)
        note=f"Still seeking {nickname}. Control so far: {visited}."
    text=(f"@ is #{active} {ROLES[role]}. {note} "+
          " | ".join(f"{k}={' and '.join(opts[k])}" for k in (*ACTION_KEYS,"w") if k in opts))
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text)]
