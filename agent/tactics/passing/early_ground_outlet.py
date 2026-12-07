"""Estimate whether an early short pass can reach a teammate who can keep possession."""
from math import dist, hypot

import numpy as np

from lead_reception import ahead, dot, unit
from pass_release_routes import route
from passing_targets import held_key
from phase_controls import keys_for, options
from sampling_protocol import displayed_keys
from short_pass_projection import projected, UNIT
from shot_preparation import metres

BUTTONS = ("6", "p", "l", "h", "r")

def kick_features(rows,i,key):
    s=rows[i]["state"];n=s["active"];pos=metres(s["ours"][n]);v=metres(s["ours_direction"][n])
    ball=metres(s["ball"]);bv=metres(s["ball_direction"])
    threats=[(dist(pos,metres(p)),j) for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if on]
    gap,j=min(threats);rival=metres(s["theirs"][j]);rv=metres(s["theirs_direction"][j])
    axis=unit(rival[0]-pos[0],rival[1]-pos[1]);head=UNIT.get(held_key(s),(0,0))
    age=0
    for t in range(i-1,max(-1,i-20),-1):
        p=rows[t]["state"]
        if p["mode"]!="normal" or p["possession"]!=[0,n]:break
        age+=1
    return [int(key=="p"),int(key=="l"),min(gap,12),min(gap,3),age,dist(pos,ball),s["ball"][2],
            hypot(*v),hypot(*rv),dot(v,axis),dot(rv,axis),dot(head,axis),dot(bv,axis),
            *(min(15,dist(ahead(pos,v,t),ahead(rival,rv,t))) for t in (2,4,6)),
            int("sprint" in s["sticky"]),int("dribble" in s["sticky"]),pos[0]/54.4,abs(pos[1])/33,
            sum(g<5 for g,j in threats),int(n in (1,2,3,4))]


def carry_features(rows,i,key):
    s=rows[i]["state"];f=kick_features(rows,i,key);d=f[2];facing=UNIT.get(held_key(s),(0,0))
    gap_to_ball=f[5];age=f[4]
    basic=[d,min(d,3),s["ball"][0],age]
    controls=[int(key==k) for k in BUTTONS[1:]]
    locations=[*f[5:],*facing,s["ball_direction"][0]*54.4]
    interactions=[b*v for b in controls for v in (min(d,5),min(age,8),gap_to_ball,f[9],f[15],facing[0])]
    return [*basic,*controls,*locations,*interactions]


def outlet_features(rows,i,head,target):
    s=rows[i]["state"];n=target["shirt"];body=metres(s["ball"]);dest=metres(s["ours"][n]);v=metres(s["ours_direction"][n])
    dx,dy=dest[0]-body[0],dest[1]-body[1];d=max(.1,hypot(dx,dy));axis=unit(dx,dy)
    opp=[j for j,on in enumerate(s["theirs_active"]) if on]
    blocker=min(opp,key=lambda j:dist(metres(s["theirs"][j]),dest));en=metres(s["theirs"][blocker]);ev=metres(s["theirs_direction"][blocker])
    to_receiver=unit(dest[0]-en[0],dest[1]-en[1])
    release=float(probability(kick_features(rows,i,"p"),head))
    # Swept clearance ahead of the pass. Continuous closest-approach calculation on three possible ball speeds.
    margins=[]
    for speed in (.9,1.5,2.2):
        delivery=min(35,d/speed);end=projected(s,"ours",n,min(10,delivery));flight=((end[0]-body[0])/delivery,(end[1]-body[1])/delivery)
        clearance=[]
        for j in opp:
            pos=projected(s,"theirs",j,3);vel=metres(s["theirs_direction"][j])
            dx0,dy0=pos[0]-body[0],pos[1]-body[1];ux,uy=vel[0]-flight[0],vel[1]-flight[1]
            t=min(delivery,max(0,-(dx0*ux+dy0*uy)/max(.001,ux*ux+uy*uy)))
            clearance.append(hypot(dx0+t*ux,dy0+t*uy))
        margins.append(min(clearance))
    return [release,target["lane"],target["room"],float(target["offside"]),d, target["gain"],*margins,
            abs(body[1]),abs(dest[1]),dest[0],dot(v,axis),dist(en,dest),dot(ev,to_receiver),
            sum(dist(metres(s["theirs"][j]),dest)<6 for j in opp),int(n==0),release*min(6,target["lane"]),release*min(8,target["room"])]


def probability(x,h):
    z=np.clip((np.asarray(x)[...,:h["dimension"]]-h["mean"])/h["scale"],-4,4)
    return 1/(1+np.exp(-np.clip(z@h["weights"]+h["bias"],-35,35)))


def offer(rows, index, original, cfg):
    """Describe the two native options using only observations through this decision."""
    if original != "6":
        return None
    state = rows[index]["state"]
    x = carry_features(rows, index, original)
    risk = float(probability(x, cfg["carry"]))
    if risk < .12 or risk >= cfg["carry_cut"] or x[0] < 2.5:
        return None
    heading = held_key(state)
    if not heading:
        return None
    target = route(state, heading, "p")
    if not target or target["offside"] or target["shirt"] == 0:
        return None
    projected = outlet_features(rows, index, cfg["release"], target)
    chance = float(probability(projected, cfg["retained"]))
    if chance < cfg["retained_cut"]:
        return None
    a = "6=carry forward"
    b = "p=play a short ground pass on your current heading"
    if (state["steps_left"] + state["active"]) % 2:
        a, b = b, a
    text = (f"Our goal is left. @ #{state['active']} controls the ball, nearest opponent {x[0]:.1f} m away. "
            f"Estimated risk a straight carry loses the ball in our half within 1 s: {round(risk*10)*10}%. "
            f"Estimated chance a ground pass is kicked, reaches an outfield teammate before an opponent, "
            f"and we hold possession through the next three ticks: {round(chance*10)*10}%. Direction at contact can change the target. "
            f"The current passing lane goes {target['gain']:+.0f} m upfield. {a} | {b}")
    return text, dict(original=original, options=["6", "p"], receiver=target["shirt"],
                      risk=round(risk, 3), retained=round(chance, 3))


def consider(game, index, key, config):
    """Evaluate the same spaced carrier decisions used in the archived risk-model samples."""
    rows = game["decisions"]
    row = rows[index]
    s = row["state"]
    n = s["active"]
    if (s["score"][1] or s["steps_left"] < 150 or not n or s["mode"] != "normal" or s["possession"] != [0, n]
            or s["ball"][0] >= 0 or key not in BUTTONS or set(row) - {"state","frame","reply","action"}):
        return None
    for j in range(index-1, max(-1,index-10), -1):
        previous = rows[j]
        old = previous["state"]
        if old["mode"] != "normal" or not old["active"] or old["possession"] != [0,old["active"]]:
            break
        if "carry_screen" in previous:
            if previous["carry_screen"] == n:
                return None
            break
    from player_context import messages_at
    normal = messages_at(game, index)[-1]["content"]
    if "From past demonstrations" not in normal or "our carrier" not in normal:
        return None
    menu = displayed_keys(normal, keys_for(*options(game["features"])))
    if len(menu) != 2 or "6" not in menu or any(k not in BUTTONS for k in menu):
        return None
    row["carry_screen"] = n
    if "max_width_m" in config and abs(metres(s["ball"])[1]) > config["max_width_m"]:
        return None
    return offer(rows, index, key, config)
