"""Compare first-touch directions when a marked player meets a ball last controlled by the opposition."""
from math import dist

from pass_release_routes import route
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from short_pass_projection import UNIT, projected
from shot_preparation import metres


def arriving(rows, i):
    s = rows[i]["state"]
    n = s["active"]
    if (not n or s["mode"] != "normal" or s["ball"][0] >= 0 or s["ball"][2] > 1.25
            or s["possession"] not in ([-1, -1], [0, n]) or sum(s["theirs_active"]) < 2):
        return
    me, ball = metres(s["ours"][n]), metres(s["ball"])
    reach = dist(me, ball)
    if reach > 5:
        return
    bv = metres(s["ball_direction"])
    arriving_gap = dist(projected(s, "ours", n, 2), (ball[0]+2*bv[0], ball[1]+2*bv[1]))
    if reach > 2.5 and arriving_gap >= reach:
        return
    marker_gap, marker = min((dist(me, metres(p)), j) for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if on)
    if marker_gap > 2.5:
        return
    owned_ticks = int(s["possession"][0] == 0)
    for row in reversed(rows[max(0,i-35):i]):
        prev = row["state"]
        if prev["mode"] != "normal" or prev["score"] != s["score"]:
            return
        team, shirt = prev["possession"]
        if team == 1:
            return dict(shirt=n, marker=marker, marker_gap=marker_gap, ball_gap=reach)
        if row.get("target_comparison", {}).get("arrival") or row.get("reply") in ("p","h","l","s"):
            return
        if team == 0:
            owned_ticks += 1
            if shirt != n or owned_ticks > 4:
                return


def exits(s):
    me = metres(s["ours"][s["active"]])
    rivals = [projected(s,"theirs",j,4) for j,on in enumerate(s["theirs_active"]) if on]
    space = {}; outlets = {}
    for key,(dx,dy) in UNIT.items():
        point = (me[0]+2.5*dx, me[1]+2.5*dy)
        if abs(point[1])>32 or point[0]<-50:
            continue
        space[key] = min(dist(point,q) for q in rivals)
        p = route(s,key,"p")
        if p and not p["offside"] and p["shirt"] and p["lane"]>=1.5 and p["room"]>=2.5:
            outlets[key] = p
    escape = max(space,key=lambda k:(space[k]+.25*UNIT[k][0],k)) if space else None
    outlet = max(outlets,key=lambda k:(min(outlets[k]["room"],8)+min(outlets[k]["lane"],5)
                 +.04*max(-15,min(outlets[k]["gain"],20)),k)) if outlets else None
    return escape, outlet, space, outlets


def cue(rows, i, key, mode):
    if key not in UNIT and key not in ("5","r"):
        return
    s = rows[i]["state"]
    for j in range(i-1,max(-1,i-6),-1):
        row = rows[j];z = row["state"]
        if (z["score"] != s["score"] or s["mode"]!="normal" or z["mode"]!="normal"
                or z["active"]!=s["active"] or s["possession"] not in ([-1,-1],[0,s["active"]])):
            break
        mark=row.get("target_comparison",{})
        if mark.get("arrival")=="start":
            heading=row["reply"]
            if (heading==mark["original"] or heading not in UNIT or key==heading
                    or any(r["reply"]!=heading for r in rows[j+1:i])
                    or dist(metres(s["ball"]),metres(s["ours"][s["active"]]))>4):
                return
            label=KEY_TO_ACTION[heading].replace("_"," ")
            return (f"@ #{s['active']} chose {label} for this first touch {(i-j)/10:.1f} s ago. "
                    f"{heading}=continue that turn | {key}={KEY_TO_ACTION[key].replace('_',' ')}",
                    dict(arrival="follow",start=j,original=key))
        if z["possession"] not in ([-1,-1],[0,s["active"]]):
            break
    f=arriving(rows,i)
    if not f and mode=="space_own_box":
        from own_box_reception import encounter
        f=encounter(rows,i)
    if not f:return
    escape,outlet,space,outlets=exits(s)
    move=outlet if mode=="outlet" and outlet else escape
    if not move or move==key or (key=="5" and held_key(s)==move):return
    heading=KEY_TO_ACTION[move].replace("_"," ")
    default=KEY_TO_ACTION[key].replace("_"," ")
    other=key if key in UNIT else held_key(s)
    alternative=f"{move}=turn {heading}, projected room {space[move]:.1f} m"
    if mode=="outlet" and move in outlets:
        p=outlets[move]
        alternative+=f", facing toward #{p['shirt']} with {p['room']:.0f} m of room"
    usual=f"{key}={default}"+(f", projected room {space[other]:.1f} m" if other in space else "")
    options=(usual,alternative) if (s["steps_left"]+s["active"])%2 else (alternative,usual)
    phase="loose ball" if s["possession"][0]==-1 else "first control"
    where="in our half"
    tag=dict(arrival="start",original=key,alternative=move,phase=phase)
    if "previous_ours" in f:
        shirt=f["previous_ours"]
        source="your earlier touch" if shirt==s["active"] else f"teammate #{shirt}'s touch"
        where=f"in our penalty area after {source}"
        tag["previous_ours"]=shirt
    return (f"@ #{s['active']} {where}, {phase}. Ball {f['ball_gap']:.1f} m away, "
            f"their #{f['marker']} {f['marker_gap']:.1f} m from you. Room estimates the nearest defender "
            "2.5 m along each heading. Choose your movement. "+" | ".join(options),
            tag)
