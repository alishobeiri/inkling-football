"""Compare straight and diagonal recovery runs when both are already in the defender's action menu."""
from math import dist
from phase_controls import keys_for,options
from sampling_protocol import displayed_keys,MENU_SUFFIX
from tactical_context import xy
from passing_targets import held_key

METRES=54.4
SYSTEM=("You defend the goal on the left. @ has two recovery runs. Follow the runner's next touch "
        "and keep the route to goal covered. The observation includes the outcome of the same two "
        "buttons in similar replayed positions. Choose one displayed button."+MENU_SUFFIX)


def geometry(s,diagonal):
    n=s["active"];r=s["possession"][1]
    sign=-1 if diagonal=="7" else 1
    def coords(v):
        x,y=xy(v)
        return x*METRES,y*METRES*sign
    x,y=coords(s["ours"][n]);cx,cy=coords(s["theirs"][r])
    vx,vy=coords(s["ours_direction"][n]);ux,uy=coords(s["theirs_direction"][r])
    others=[coords(p) for k,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and k not in (0,n)]
    other=min((dist(q,(cx,cy)) for q in others),default=99.)
    cover=sum(qx<cx and abs(qy-cy)<8 for qx,qy in others)
    return dict(depth=round(cx+METRES,2),width=round(abs(cy),2),runner_ahead=round(x-cx,2),
                lateral=round(cy-y,2),lateral_after=round(cy+4*uy-y-4*vy,2),
                gap=round(dist((x,y),(cx,cy)),2),runner_speed_x=round(ux,2),
                runner_speed_y=round(uy,2),defender_speed_x=round(vx,2),defender_speed_y=round(vy,2),
                diagonal_inward=int(y<0),diagonal_held=int(held_key(s)==diagonal),
                straight_held=int(held_key(s)=="4"),sprinting=int("sprint" in s["sticky"]),
                nearest_other=round(other,2),central_cover=cover)


def candidate(game,i):
    s=game["decisions"][i]["state"]
    if (not s["active"] or s["mode"]!="normal" or s["possession"][0]!=1 or
            not -.995<s["ball"][0]<-.28 or abs(s["ball"][1])*83.6>25):
        return None
    from player_context import messages_at
    fs=game["features"]
    if "retreat_choice" in fs:
        fs=fs.copy();fs.pop("retreat_choice")
    ordinary=messages_at(dict(game,features=fs),i)[-1]["content"]
    keys=displayed_keys(ordinary,keys_for(*options(fs)))
    if set(keys)=={"4","7"}:diagonal="7"
    elif set(keys)=={"4","1"}:diagonal="1"
    else:return None
    return diagonal,geometry(s,diagonal),ordinary


def opening(game,i):
    hit=candidate(game,i)
    if not hit:return None
    rows=game["decisions"];s=rows[i]["state"]
    # Consider the first such choice for this defender against this carrier. Brief loose touches
    # and repeated key presses should not turn one intervention into a stream of new decisions.
    for j in range(i-1,max(-1,i-24),-1):
        z=rows[j]["state"]
        if (z["mode"]!="normal" or z["score"]!=s["score"] or z["active"]!=s["active"]
                or z["possession"] not in (s["possession"],[-1,-1])):break
        if candidate(game,j):return None
    return hit
