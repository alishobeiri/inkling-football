"""Describe escapes from a blocked carry and genuine lofted deliveries to onside box runners."""
from math import dist

from crossing_play import central, wide_delivery
from onside_passing import margin
from passing_targets import held_key, receiver_on_heading, receivers
from phase_controls import keys_for, options
from sampling_protocol import displayed_keys
from tactical_context import direction, lane_gap, xy
from turnover_steps import VECTORS

M=54.4
SYSTEM=("You control @ and attack right. Keep the ball when the forward running lanes close. "
        "Turn away from pressure or play back to a teammate with room to receive. Check that the passing lane "
        "is still open after you turn. From the wing, look for an onside central runner who can get to a lob. "
        "If you receive a cross with a clear shot, finish. A direction sets the aim, p plays a short pass "
        "and h plays a loft. Choose one listed button.")


def rival_positions(s):
    now=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    future=[(x+4*u,y+4*v) for (x,y),(u,v) in zip(now,[xy(p) for p,on in
            zip(s["theirs_direction"],s["theirs_active"]) if on])]
    return now,future


def carry_clearance(me,k,worlds,length):
    u,v=VECTORS[k]
    end=(me[0]+length*u/M,me[1]+length*v/M)
    if not -.96<end[0]<.98 or abs(end[1])*M>33:
        return 0.
    return min(min(lane_gap(me,end,rivals)*M,min(dist(end,p)*M for p in rivals)) for rivals in worlds)


def recycled(s,previous,*,require_block=True):
    x,y,targets=receivers(s,previous)
    me=x,y
    rivals=rival_positions(s)
    gap=min(dist(me,p)*M for p in rivals[0])
    if require_block and gap>8:
        return None
    # Consider straight and diagonal running lanes. A free diagonal still lets us advance.
    if require_block and max(carry_clearance(me,k,rivals,6.5) for k in ("9","6","3"))>=2.5:
        return None
    choices={}
    turns=[(carry_clearance(me,k,rivals,4),k) for k in ("7","4","1")
           if not (x<-.70 and abs(y+4*VECTORS[k][1]/M)*M<12)]
    if turns and require_block:
        room,k=max(turns)
        if room>=2.3:
            choices[k]=("turn","turn back into space",None)
    outlets=[]
    for k in ("7","4","1"):
        n,px,py=receiver_on_heading(x,y,targets,k,.16)
        end=px,py
        if (not n or (x-px)*M<3 or direction(end,me)!=k or not 5<=dist(me,end)*M<=23
                or px<-.73 and abs(py)*M<15 or margin(s,n)>-.25):
            continue
        space=min(dist(end,p)*M for group in rivals for p in group)
        lane=min(lane_gap(me,end,group)*M for group in rivals)
        if space<max(4,gap+1.25) or lane<2.2:continue
        outlets.append((min(space,10)+min(lane,7)-.12*dist(me,end)*M,k,n))
    if outlets:
        _,k,n=max(outlets)
        if k==held_key(s):
            choices["p"]=("back_pass",f"short pass back to open #{n}",n)
        else:
            choices[k]=("aim_back",f"turn back toward open #{n} for a short pass",n)
    return choices or None


def cross_choices(s,previous):
    x,y,targets=receivers(s,previous)
    if x<.46 or abs(y)*M<13:
        return None
    rivals=rival_positions(s)
    current_gap=min(dist((x,y),p)*M for p in rivals[0])
    candidates=[]
    for j,rx,ry in targets:
        if (not j or rx<.63 or abs(ry)*M>14 or (abs(y)-abs(ry))*M<6 or
                margin(s,j)>-.5 or not 10<=dist((x,y),(rx,ry))*M<=36):
            continue
        aim=direction((rx,ry),(x,y))
        if aim=="5" or receiver_on_heading(x,y,targets,aim,.44)[0]!=j:
            continue
        room=min(dist((rx,ry),p)*M for group in rivals for p in group)
        if room<2 or (aim!=held_key(s) and current_gap<1.7):
            continue
        value=min(room,6)+2*(s["ours_roles"][j]==9)+2*rx-abs(ry)*5
        candidates.append((value,j,aim))
    if not candidates:return None
    _,n,aim=max(candidates)
    role="striker" if s["ours_roles"][n]==9 else "runner"
    if held_key(s)==aim:
        return {"h":("cross",f"lob the cross toward the onside {role} #{n} in the middle",n)}
    return {aim:("aim_cross",f"aim inward at the onside {role} #{n} before the cross",n)}


def fresh_touch(rows,i):
    s=rows[i]["state"]
    for r in reversed(rows[max(0,i-7):i]):
        z=r["state"]
        if z["mode"]!="normal" or z["active"]!=s["active"] or z["possession"]!=s["possession"] or z["score"]!=s["score"]:
            break
        if r.get("reply") in ("p","h","l","s"):return False
    return True


def receiving_cross(rows,i,s):
    n=s["active"]
    if not central(s["ours"][n]) or not .62<s["ball"][0] or abs(s["ball"][1])*83.6>16:
        return False
    for r in reversed(rows[max(0,i-40):i]):
        z=r["state"]
        if z["score"]!=s["score"] or z["possession"][0]==1 or z["mode"]!="normal":break
        if wide_delivery(r) and z["active"]!=n:return True
        if z["possession"][0]==0 and z["active"]!=n and not wide_delivery(r) and r.get("reply") in ("p","l","s"):break
    return False


def read(game,i):
    from player_context import messages_at
    rows=game["decisions"];s=rows[i]["state"];n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or not fresh_touch(rows,i):
        return None
    fs=game["features"].copy()
    mode=fs.pop("possession_routes")["mode"]
    previous=rows[i-1]["state"] if i and rows[i-1]["state"]["score"]==s["score"] else None
    actions={}
    if mode in ("recycle","combined"):
        actions.update(recycled(s,previous) or {})
        # Recheck the named outlet after the turn, even if the carrier drew the marker away.
        if previous and previous["active"]==n and previous["possession"]==[0,n] and rows[i-1].get("reply") in ("7","4","1"):
            head=rows[i-1]["reply"]
            if held_key(s)==head and held_key(previous)!=head:
                earlier=recycled(previous,rows[i-2]["state"] if i>=2 else None)
                if earlier and head in earlier and earlier[head][0]=="aim_back":
                    still=recycled(s,previous,require_block=False)
                    if still and "p" in still and still["p"][2]==earlier[head][2]:
                        actions["p"]=still["p"]
    if mode in ("cross","combined"):
        if receiving_cross(rows,i,s):
            me=xy(s["ours"][n])
            rivals=[xy(p) for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if j and on]
            if rivals and max(lane_gap(me,(1,post),rivals) for post in (-.05,.05))*M>1.7:
                actions["s"]=("finish","shoot from the cross",None)
        else:
            actions.update(cross_choices(s,previous) or {})
    if not actions:return None
    base=messages_at(dict(game,features=fs),i)[-1]["content"]
    controls=keys_for(*options(fs))
    keys=displayed_keys(base,controls)
    if not keys:return None
    usual=base.split("preference is ",1)[1][0] if "preference is " in base else next(iter(keys))
    labels={k:controls[k].replace("_"," ") for k in keys}
    if "5" in labels:labels["5"]="continue with current controls"
    labels.update({k:desc for k,(tag,desc,target) in actions.items()})
    tags={tag for tag,desc,target in actions.values()}
    facts=[]
    if tags & {"turn","aim_back","back_pass"}:
        facts.append("You face a safe return pass." if "back_pass" in tags else "The straight and diagonal forward running lanes are blocked.")
    if tags & {"aim_cross","cross"}:facts.append("You have the ball wide with a central target for a loft.")
    if "finish" in tags:facts.append("You have received the cross in the middle with a shooting lane.")
    text=" ".join(facts)+" "+" | ".join(f"{k}={v}" for k,v in sorted(labels.items()))
    return text,usual,tuple(labels),{k:tag for k,(tag,desc,target) in actions.items()}


def briefing(game,i):
    choice=read(game,i)
    return choice[:3] if choice else None


def messages(game,i):
    choice=read(game,i)
    if choice:
        return [dict(role="system",content=game["features"]["possession_routes"]["system"]),
                dict(role="user",content=choice[0])]
