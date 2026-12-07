"""Give Inkling the onside alternatives as it releases a buffered pass button."""
from math import dist
from moving_offside import projection
from onside_passing import POWER, margin
from pass_gauge import target
from passing_targets import held_key, receivers
from sampling_protocol import MENU_SUFFIX
from tactical_context import KEYS, lane_gap, xy

SYSTEM=("You control @ and attack right. Releasing the pass button commits the aim as the kick starts. "
        "Choose an open teammate who will be onside when the ball is played. Choose one displayed button."+MENU_SUFFIX)

def snapshot(rows,i,proposed):
    if i<1 or proposed not in (*KEYS,"5"):return None
    prev=rows[i-1];k=prev.get("reply");s=rows[i]["state"];n=s["active"]
    head=held_key(s)
    if k not in POWER or not n or not head or s["mode"]!="normal" or s["possession"]!=[0,n]:return None
    if sum(s["theirs_active"])<2:return None
    start=i
    while start>0 and rows[start-1].get("reply")==k:
        start-=1
        z=rows[start]["state"]
        if i-start>5 or z["active"]!=n or z["possession"]!=[0,n] or z["mode"]!="normal" or z["score"]!=s["score"]:return None
    from offside_attempt import initial_request
    if not initial_request(rows,start):return None
    aim=proposed if proposed in KEYS else head
    pitch=receivers(s,prev["state"]);duration=i-start
    def route(heading):
        shirt,x,y=target(pitch,k,heading,duration,0,1.0)
        return shirt,(x,y)
    shirt,end=route(aim)
    if not shirt:return None
    margins=[margin(s,shirt),projection(s,shirt,3),projection(s,shirt,6)]
    if margins[0]<-2.5 or max(margins)<.45:return None
    rivals=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    origin=pitch[:2];best=None
    for other in KEYS:
        if other==aim:continue
        mate,where=route(other)
        if not mate or mate==shirt:continue
        if max(margin(s,mate),projection(s,mate,3),projection(s,mate,6))>-.8:continue
        length=dist(origin,where)*54.4
        if not 4<length<38:continue
        space=min(dist(p,where)*54.4 for p in rivals)
        lane=lane_gap(origin,where,rivals)*54.4
        if space<3.0 or lane<1.75:continue
        progress=(where[0]-origin[0])*54.4
        # A backward loft can put our own goal at risk.
        if k=="h" and progress< -2.5:continue
        rank=(other==head, min(10,lane)*.8+min(8,space)*.55+progress*.25-length*.10)
        if best is None or rank>best[0]:best=(rank,other,mate)
    if best is None:return None
    _,alternative,mate=best
    return dict(proposed=proposed,key=k,shirt=shirt,other=alternative,mate=mate,
                now=margins[0],near=margins[1],late=margins[2],ticks=duration,changed=aim!=head,
                turn_from_risky=alternative!=head)

def cue(rows,i,proposed,rule):
    f=snapshot(rows,i,proposed)
    if not f:return None
    if rule=="already_beyond" and f["now"]<.45:return None
    if rule=="safe_original_heading" and f["turn_from_risky"]:return None
    if rule=="changing_aim" and not f["changed"]:return None
    if rule=="ground" and f["key"]!="p":return None
    if rule=="forward_support" and not forward_support(rows[i]["state"],f["mate"]):return None
    return (f"The pass button is coming up. Along this aim, #{f['shirt']} risks being beyond the line at the kick. "
            f"#{f['mate']} has an open onside lane. {f['other']}=aim the pass at #{f['mate']} now | "
            f"{proposed}=continue the pass toward #{f['shirt']}",proposed,(f["other"],proposed))

def forward_support(s,mate):
    return (s["ours"][mate][0]-s["ball"][0])*54.4>=2

def decide(game,i,choose):
    from pass_review import decide as ordinary
    proposed=ordinary(game,i,choose)
    read=cue(game["decisions"],i,proposed,game["features"]["kick_release_aim"]["rule"])
    if read:
        game["decisions"][i]["release_reply"]=proposed
        return choose([dict(role="system",content=SYSTEM),dict(role="user",content=read[0])])
    return proposed

def briefing(game,i):
    r=game["decisions"][i]
    if r.get("release_reply"):
        return cue(game["decisions"],i,r["release_reply"],game["features"]["kick_release_aim"]["rule"])

def messages(game,i):
    read=briefing(game,i)
    if read:return [dict(role="system",content=SYSTEM),dict(role="user",content=read[0])]
