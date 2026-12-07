"""Read a possibly queued kick when a defender loses the ball during a challenge near the byline."""
from math import dist
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres

SYSTEM=("You control @ and defend the left goal. A pass can stay queued even when a challenge knocks the "
        "ball loose. If your pending kick might travel across your own goal, aim up the near side while "
        "you can still reach it. Choose one displayed button."+MENU_SUFFIX)


def opportunity(rows,i,k):
    s=rows[i]["state"];n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"][0]!=-1 or k not in "123456789rRx":return
    bx,by=metres(s["ball"])
    if bx>-28 or abs(by)<8 or s["ball"][2]>1.65 or dist(metres(s["ours"][n]),(bx,by))>3.0:return
    # Only the keeper-side or infield choices can send this pass back across our goalmouth.
    if k not in (("7","8","4","9") if by>0 else ("1","2","4","3")):return
    opponent=False
    for j in range(i-1,max(-1,i-20),-1):
        r=rows[j];z=r["state"]
        if z["active"]!=n or z["mode"]!="normal" or z["score"]!=s["score"]:return
        if z["possession"][0]==1:opponent=True
        if r["reply"] in ("s","h","l","p"):
            if r["reply"]=="s" or not opponent or z["possession"]!=[0,n] or z["ball"][0]>=0:return
            contact=next(t for t in range(j+1,i) if rows[t]["state"]["possession"][0]==1)
            if any(a["state"]["possession"]==[0,n] for a in rows[contact+1:i]):return
            aim="3" if by>0 else "9"
            text=(f"#{n} requested a pass before the opponent got a touch. The loose ball is still within reach "
                  f"near our goal and the kick may still fire. {aim}=aim up the near touchline | "
                  f"{k}={KEY_TO_ACTION[k].replace('_',' ')}")
            return dict(start=j,aim=aim,key=k,text=text)


def opening(rows,i,k,event,ask):
    q=opportunity(rows,i,k);assert q and all(event[a]==b for a,b in q.items())
    return ask(SYSTEM,q["text"])


def follow(rows,start,i,k,event,ask):
    if rows[start]["reply"]!=event["aim"]:return k
    q=opportunity(rows,i,k)
    return ask(SYSTEM,q["text"]) if q and q["start"]==event["start"] else k




def read(rows, i, key):
    event = opportunity(rows, i, key)
    if not event:
        return None, None
    for j in range(event["start"]+1, i):
        previous = rows[j].get("interrupted_pass")
        if previous and previous.get("opened_for") == event["start"]:
            if i-j > 8 or rows[j]["reply"] != previous["aim"]:
                return None, None
            return event["text"], dict(follows=j, original=key)
    return event["text"], dict(opened_for=event["start"], aim=event["aim"], original=key)


def messages(game, i):
    rows = game["decisions"]
    tag = rows[i].get("interrupted_pass")
    if tag:
        text, expected = read(rows, i, tag["original"])
        assert expected == tag
        return [dict(role="system", content=game["features"]["interrupted_pass_aim"]["system"]),
                dict(role="user", content=text)]


def decide(game, i, choose):
    from protect_lead_pass import decide as normal
    features = game["features"].copy()
    cfg = features.pop("interrupted_pass_aim")
    key = normal(dict(game, features=features), i, choose)
    text, meta = read(game["decisions"], i, key)
    if meta:
        game["decisions"][i]["interrupted_pass"] = meta
        return choose([dict(role="system", content=cfg["system"]), dict(role="user", content=text)])
    return key
