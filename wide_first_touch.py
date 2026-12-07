"""Offer a wide carry when an outfielder receives while moving back toward our goal."""
from math import dist,hypot
from phase_controls import keys_for
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres

SYSTEM=("You control @ in your defensive third. If you receive moving back toward your goal, a pass "
        "into the middle can leave the receiver facing immediate pressure. A few touches toward the near "
        "touchline can open the passing angle. Keep checking where the nearest opponent will arrive. "
        "Choose one displayed button."+MENU_SUFFIX)


def lane(s,side):
    n=s["active"];x,y=metres(s["ours"][n]);u,v=metres(s["ours_direction"][n])
    if side*y<0 or abs(y)>31:return
    # Retain some current momentum through the turn. Check the corridor at each
    # time against the rivals' movements, including the last planned touch.
    room=50
    for t in (1,3,5):
        pos=(x+u*min(2,t),y+v*min(2,t)+side*.50*t)
        if pos[0]<-53 or abs(pos[1])>34:return
        room=min(room,min(dist(pos,projected(s,"theirs",j,t)) for j,on in enumerate(s["theirs_active"]) if on))
    return room


def offer(rows,i,key):
    if key!="h" or i<1:return
    s=rows[i]["state"];n=s["active"];x,y=metres(s["ours"][n]);u,v=metres(s["ours_direction"][n])
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or x>-22 or not 2<=abs(y)<=25:return
    if hypot(u,v)<.2 or u>-.08:return
    if all(r["state"]["possession"]==[0,n] for r in rows[max(0,i-4):i]):return
    for r in reversed(rows[max(0,i-4):i]):
        if r["state"]["possession"]!=[0,n]:break
        if r["reply"] in ("p","h","s","l"):return
    side=1 if y>0 else -1;room=lane(s,side)
    if room is None or room<2:return
    aim="2" if side>0 else "8"
    text=(f"@ is moving back toward our goal on the first touch. There is room for a few touches "
          f"toward the near sideline. {aim}=carry wider to open a passing angle | h=lob from this position")
    return dict(key=key,aim=aim,side=side,text=text)


def opening(rows,i,key,event,ask):
    q=offer(rows,i,key);assert q and all(v==event[k] for k,v in q.items())
    return ask(SYSTEM,q["text"])


def follow_text(rows,start,i,key,event):
    aim=event["aim"];initial=rows[start]["state"];s=rows[i]["state"]
    if i-start>=5 or any(r["reply"]!=aim for r in rows[start:i]):return None
    if (s["score"]!=initial["score"] or s["mode"]!="normal" or s["active"]!=initial["active"]
            or s["possession"]!=initial["possession"]):return None
    room=lane(s,event["side"])
    if key==aim or room is None or room<1.5:return None
    return (f"You chose to carry toward the near touchline. The next few metres are still open. "
               f"{aim}=take another touch wider | {key}={keys_for(True,True,True)[key].replace('_',' ')} now")


def follow(rows,start,i,key,event,ask):
    text=follow_text(rows,start,i,key,event)
    return ask(SYSTEM,text) if text else key


def read(rows,i,key):
    for j in range(i-1,max(-1,i-5),-1):
        previous=rows[j].get("wide_carry")
        if previous and previous.get("opening"):
            event=offer(rows,j,previous["original"])
            text=follow_text(rows,j,i,key,event)
            if text:return text,dict(original=key,follows=j)
            if all(r["reply"]==event["aim"] for r in rows[j:i]):return None,None
            break
    event=offer(rows,i,key)
    if event:return event["text"],dict(original=key,opening=True)
    return None,None


def messages(game,i):
    rows=game["decisions"];tag=rows[i]["wide_carry"]
    text,expected=read(rows,i,tag["original"])
    assert tag==expected
    return [dict(role="system",content=game["features"]["wide_first_touch"]["system"]),dict(role="user",content=text)]


def decide(game,i,choose):
    from protect_lead_pass import decide as usual
    features=game["features"].copy()
    cfg=features.pop("wide_first_touch")
    key=usual(dict(game,features=features),i,choose)
    text,meta=read(game["decisions"],i,key)
    if not meta:return key
    game["decisions"][i]["wide_carry"]=meta
    return choose([dict(role="system",content=cfg["system"]),dict(role="user",content=text)])


