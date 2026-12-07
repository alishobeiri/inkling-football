"""Offer a shorter clearance or a ground outlet when an outfielder would shoot in our half."""
from math import dist

from passing_targets import held_key, receiver_on_heading, receivers
from player_context import KEY_TO_ACTION
from tactical_context import KEYS, direction, lane_gap, xy

GUIDE = ("You control @ in your own half. Shoot here is a clearance. Repeating Shoot can charge the kick "
         "while a challenger arrives. Releasing the button lets the engine attempt the kick. A short pass "
         "can instead find a free teammate, including our keeper. Choose one displayed button on each tick.")


def outlet(s, previous):
    mx, my, targets = receivers(s, previous)
    me = (mx, my)
    held = held_key(s)
    rivals = [xy(p) for p, on in zip(s["theirs"], s["theirs_active"]) if on]
    motions = [xy(v) for v,on in zip(s["theirs_direction"],s["theirs_active"]) if on]
    future = [(x+3*u,y+3*v) for (x,y),(u,v) in zip(rivals,motions)]
    candidates = []
    for key in KEYS:
        n,x,y = receiver_on_heading(mx,my,targets,key,.16)
        end = (x,y)
        metres = dist(me,end)*54.4
        # The assisted target must lie near the selected direction, including during the wind-up.
        if not 4 <= metres <= 26 or direction(end,me) != key or abs(y)*54.4 > 33:
            continue
        lane = min(lane_gap(me,end,rivals),lane_gap(me,end,future))*54.4
        space = min(dist(p,end) for p in rivals+future)*54.4
        if lane < 2.5 or space < 4:
            continue
        if n == 0 and (space < 8 or (1+x)*54.4 < 4 or lane < 4):
            continue
        score = min(lane,7)+.55*min(space,10)-.12*metres+.12*(x-mx)*54.4+2*(key==held)
        candidates.append((score,key,n,metres))
    return max(candidates,default=None)


def ordinary(game,i):
    from player_context import messages_at
    base = game["features"].copy()
    del base["clearance_release"]
    prompt = messages_at(dict(game,features=base),i)[-1]["content"]
    if "preference is " in prompt:
        return prompt.split("preference is ")[1][0]
    return None


def briefing(game,i):
    rows = game["decisions"]
    s = rows[i]["state"]
    n = s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]>=-.08:
        return None
    previous = rows[i-1]["state"] if i else None
    same = previous and previous["active"]==n and previous["possession"]==[0,n] and previous["score"]==s["score"] and previous["mode"]=="normal"
    approach = game["features"]["clearance_release"]["mode"]
    base = ordinary(game,i)
    if base is None:
        return None
    if approach == "release":
        if base!="s" or not same or rows[i-1].get("reply")!="s":
            return None
        prompt = "You pressed Shoot and still have the ball in our half. s=keep charging the clearance | 5=release the shot button now"
        return prompt,("s","5"),dict(button="5",phase="release")

    # If Inkling chose Pass instead of Shoot, it can aim at the same receiver during the wind-up.
    for j in range(i-1,max(-1,i-8),-1):
        old=rows[j]["state"]
        if old["active"]!=n or old["possession"]!=s["possession"] or old["score"]!=s["score"] or old["mode"]!="normal":
            break
        action=rows[j].get("reply")
        if action=="p":
            if ordinary(game,j)!="s":
                break
            target=outlet(old,rows[j-1]["state"] if j else None)
            if target is None:
                break
            _,head,receiver,_=target
            if any(rows[k].get("reply") != ("5" if held_key(rows[k]["state"])==head else head) for k in range(j+1,i)):
                break
            k="5" if held_key(s)==head else head
            if k==base:
                return None
            to="the keeper" if receiver==0 else f"#{receiver}"
            aim=f"keep the pass aimed at {to}" if k=="5" else f"aim {KEY_TO_ACTION[k].replace('_',' ')} at {to}"
            prompt=f"The short pass to {to} is queued. {base}={KEY_TO_ACTION[base].replace('_',' ')} | {k}={aim}"
            return prompt,(base,k),dict(button=k,phase="aim",receiver=receiver)
        if action in ("s","h","l"):
            break
    if base!="s":
        return None
    target=outlet(s,previous)
    if target is None:
        return None
    _,key,receiver,metres=target
    to="our goalkeeper" if receiver==0 else f"#{receiver}"
    gap=min(dist(xy(p),xy(s["ours"][n])) for p,on in zip(s["theirs"],s["theirs_active"]) if on)*54.4
    status="A challenger is within 3 m." if gap<3 else "You have room to distribute."
    prompt=(f"Our half. {status} {to} has space {round(metres/3)*3} m away, {KEY_TO_ACTION[key].replace('_',' ')}. "
            f"s=shoot to clear | p=play a short ground pass to {to}")
    return prompt,("s","p"),dict(button="p",phase="pass",receiver=receiver)


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["clearance_release"]["system"]),dict(role="user",content=cue[0])]
