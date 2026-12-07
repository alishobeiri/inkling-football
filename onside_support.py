"""Give a pressured passer an onside support route and recheck that route after turning."""
from math import dist

from moving_offside import projection
from onside_passing import POWER, margin
from passing_targets import held_key, receivers, receiver_on_heading
from phase_controls import keys_for, options
from sampling_protocol import MENU_SUFFIX, displayed_keys
from tactical_context import KEYS, direction, lane_gap, xy

M=54.4
SYSTEM=("We attack right. The receiver must be onside when the foot plays the ball. The line and runner "
        "can move during the kick. Under pressure, a runner level with the line may be a poor outlet. "
        "Use the open support player when the lane stays clear. Aim first and then play the ground pass. "
        "Choose one displayed button."+MENU_SUFFIX)


def option(s, pitch, aim, opponents):
    mx,my,_=pitch
    n,x,y=receiver_on_heading(*pitch,aim,POWER["p"])
    length=dist((x,y),(mx,my))*M
    if (not n or not 4<=length<=24 or direction((x,y),(mx,my))!=aim or x<mx-.43
            or max(margin(s,n),projection(s,n,5))>-2 or x<-.72 and abs(y)*M<15):
        return None
    lane=lane_gap((mx,my),(x,y),opponents)*M
    room=min(dist((x,y),q) for q in opponents)*M
    if room<4 or lane<2.2:
        return None
    score=min(room,9)+min(lane,7)+.08*(x-mx)*M-.06*length
    return score,n


def origin(game,i):
    rows=game["decisions"];s=rows[i]["state"];n=s["active"]
    head=held_key(s)
    if (not n or not head or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]>.67
            or sum(s["theirs_active"])<2):
        return None
    rivals=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    if min(dist(xy(s["ours"][n]),p) for p in rivals)*M>7:
        return None
    # Leave the aim of an earlier kick alone, including across a loose dribble touch.
    for r in reversed(rows[max(0,i-15):i]):
        z=r["state"]
        if z["active"]!=n or z["mode"]!="normal" or z["possession"] not in ([0,n],[-1,-1]) or z["score"]!=s["score"]:break
        if r.get("reply") in (*POWER,"s"):return None
    from player_context import messages_at
    fs=game["features"].copy();fs.pop("onside_support")
    normal=messages_at(dict(game,features=fs),i)[-1]["content"]
    keys=displayed_keys(normal,keys_for(*options(fs)))
    kick_keys=keys.keys() & POWER.keys()
    if not kick_keys or "s" in keys:return None
    pitch=receivers(s,rows[i-1]["state"] if i else None)
    if not pitch[2]:return None
    risky=set()
    for k in kick_keys:
        target,_,_=receiver_on_heading(*pitch,head,POWER[k])
        if s["ours"][target][0]<=0:continue
        if max(margin(s,target),projection(s,target,3),projection(s,target,6))>-.8:
            risky.add(k)
    if not risky:return None
    supported=[]
    for aim in KEYS:
        result=option(s,pitch,aim,rivals)
        if result and (aim!=head or "p" not in risky):
            score,receiver=result
            supported.append((score+2*(aim==head),aim,receiver))
    if not supported:return None
    _,aim,receiver=max(supported)
    usual=normal.split("preference is ",1)[1][0] if "preference is " in normal else next(iter(keys))
    safe={k:v.replace("_"," ") for k,v in keys.items() if k not in risky}
    if aim==head:safe["p"]=f"play to onside support #{receiver}"
    else:safe[aim]=f"turn toward onside support #{receiver}"
    safe.setdefault("5","keep moving and let the runner reset")
    cue="Their pressure is closing. The forward pass risks offside during its wind-up. "
    return cue+" | ".join(f"{k}={v}" for k,v in safe.items()),usual,tuple(safe),aim,receiver


def briefing(game,i):
    rows=game["decisions"];s=rows[i]["state"];head=held_key(s)
    if i and head and s["mode"]=="normal" and s["possession"]==[0,s["active"]]:
        prev=rows[i-1];before=prev["state"]
        if (prev.get("reply")==head and held_key(before)!=head and before["active"]==s["active"]
                and before["possession"]==s["possession"] and before["mode"]=="normal" and before["score"]==s["score"]):
            route=origin(game,i-1)
            if route and route[-2]==head:
                checked=option(s,receivers(s,before),head,[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on])
                if checked and checked[1]==route[-1]:
                    from player_context import messages_at
                    fs=game["features"].copy();fs.pop("onside_support")
                    normal=messages_at(dict(game,features=fs),i)[-1]["content"]
                    keys=displayed_keys(normal,keys_for(*options(fs)))
                    usual=normal.split("preference is ",1)[1][0] if "preference is " in normal else next(iter(keys))
                    return (f"You have turned. Support #{checked[1]} is onside and the lane is still open. "
                            "p=play the short ground pass now | 5=carry on this heading",usual,("p","5"))
    value=origin(game,i)
    return value[:3] if value else None


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["onside_support"]["system"]),dict(role="user",content=cue[0])]
