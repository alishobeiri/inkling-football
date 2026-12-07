"""Find a free ground outlet outside a forward passing lane occupied only by offside runners."""
from math import cos, radians, dist, hypot, sin, pi
from moving_offside import projection
from offside_attempt import initial_request
from onside_passing import POWER, margin
from passing_targets import held_key, receivers, receiver_on_heading
from tactical_context import KEYS, lane_gap, xy

def across_line(rows,i,button):
    s=rows[i]["state"]
    heading=held_key(s)
    if button not in POWER or heading not in ("9","6","3") or not s["active"] or not initial_request(rows,i):
        return
    ox,oy=xy(s["ours"][s["active"]])
    ux,uy=cos(KEYS.index(heading)*pi/4),sin(KEYS.index(heading)*pi/4)
    plausible=[]
    for shirt,(p,on) in enumerate(zip(s["ours"],s["ours_active"])):
        if not on or shirt in (0,s["active"]):continue
        x,y=xy(p)
        dx,dy=(x-ox)*54.4,(y-oy)*54.4
        length=hypot(dx,dy)
        if not 2<length<=(40 if button=="p" else 55):continue
        aligned=(dx*ux+dy*uy)/length
        if aligned<cos(radians(48)):continue
        legal_now=margin(s,shirt)
        legal_soon=projection(s,shirt,4)
        plausible.append((aligned, max(legal_now,legal_soon),shirt))
    if not plausible:return
    result={}
    for width in (24,36,48):
        group=[v for v in plausible if v[0]>=cos(radians(width))]
        if group:
            smallest=min(v[1] for v in group)
            result[width]=(smallest,[v[2] for v in group])
    return result

def square_support(rows,i):
    s=rows[i]["state"]
    pitch=receivers(s,rows[i-1]["state"] if i else None)
    origin=pitch[:2]
    rivals=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    options=[]
    for aim in KEYS:
        who,x,y=receiver_on_heading(*pitch,aim,POWER["p"])
        if who==0 or max(margin(s,who),projection(s,who,4))> -1.5:continue
        dx=(x-origin[0])*54.4
        length=dist(origin,(x,y))*54.4
        if not 4<=length<=22 or not -12<=dx<=7:continue
        # Exclude backwards routes that could take the ball back into our penalty area.
        if x<-.69 and dx<0:continue
        clearance=lane_gap(origin,(x,y),rivals)*54.4
        room=min(dist((x,y),p)*54.4 for p in rivals)
        if room<3.5 or clearance<2.2:continue
        options.append((min(clearance,8)+.65*min(room,9)-.07*length,aim,who))
    if options:
        return max(options)[1:]
