"""Read inward passes from a wide opponent and show the controlled defender their cover."""
from math import dist, hypot

from opponent_receiver import METRES, NO_PASS, encode, probabilities, weights
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from tactical_context import direction, xy

GUIDE = ("Our goal is on the left. @ is the single outfielder you control. When a teammate "
         "contains a wide attacker, stay between the inside runner and our goal. Read the "
         "pass as it leaves the wing. Step in only when you can reach the ball. Choose one button.")


def inside(s, passer, x, y):
    wide = xy(s["theirs"][passer])[1]
    return (-.98 < x < -.18 and abs(y)*METRES <= 20 and
            (abs(wide)-abs(y))*METRES >= 4)


def read(game, index):
    rows=game["decisions"];s=rows[index]["state"];cfg=game["features"]["inside_runner"]
    if s["mode"]!="normal" or s["possession"][0]==0 or not s["active"]:return None
    bx,by=xy(s["ball"])
    if not -.995<bx<-.12:return None
    side,owner=s["possession"]
    if side==1:
        if cfg["phase"]=="flight" or owner==0 or abs(by)*METRES<15:return None
        x,mask=encode(s)
        p=probabilities(x,mask,weights(cfg["path"],cfg["sha256"]))[:NO_PASS]
        receiver=int(p.argmax())
        if receiver==0 or p[receiver]<.28:return None
        rx,ry=xy(s["theirs"][receiver]);ux,uy=xy(s["theirs_direction"][receiver])
        target=rx+4*ux,ry+4*uy
        if not inside(s,owner,*target):return None
        return "before",owner,receiver,target
    # Only a recent opposing touch in the same passage can initiate this cue.
    start=None
    for row in reversed(rows[max(0,index-10):index]):
        prev=row["state"]
        if prev["mode"]!="normal" or prev["score"]!=s["score"] or prev["possession"][0]==0:break
        if prev["possession"][0]==1:
            start=prev;break
    if start is None:return None
    owner=start["possession"][1];sx,sy=xy(start["ball"]);vx,vy=xy(s["ball_direction"])
    if (not owner or sx>=0 or abs(sy)*METRES<15 or vy*(1 if sy>0 else -1)*METRES>-.42
            or s["ball"][2]>2.1):return None
    best=None
    for n,(pos,vel,on) in enumerate(zip(s["theirs"],s["theirs_direction"],s["theirs_active"])):
        if not n or not on or n==owner:continue
        x,y=xy(pos);dx,dy=xy(vel)
        for ticks in (2,4,6,8,10):
            target=x+ticks*dx,y+ticks*dy
            if not inside(start,owner,*target):continue
            miss=dist(target,(bx+.86*ticks*vx,by+.86*ticks*vy))*METRES
            cost=miss+.13*ticks
            if miss<=3.3 and (best is None or cost<best[0]):best=cost,n,target
    if best is None:return None
    return "flight",owner,best[1],best[2]


def cover(s, event):
    phase,owner,receiver,(rx,ry)=event
    active=s["active"];mx,my=xy(s["ours"][active]);ux,uy=xy(s["ours_direction"][active])
    distances={i:dist(xy(p),(rx,ry))*METRES for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if i and on}
    gap=distances[active]
    if not 2<gap<16 or gap>min(distances.values())+2.0:return None
    passer=xy(s["theirs"][owner])
    other=min(dist(xy(p),passer)*METRES for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if i not in (0,active) and on)
    # Stay with a winger one can already challenge unless another player can contain him.
    if phase=="before" and (other>10 or other>dist((mx,my),passer)*METRES+1):return None
    gx,gy=-55/METRES-rx,-ry
    length=max(.001,hypot(gx,gy));buffer=2.2/METRES
    shield=(rx+buffer*gx/length,ry+buffer*gy/length)
    key=direction(shield,(mx+2*ux,my+2*uy))
    if dist((mx,my),shield)*METRES<1.4 or key=="5":key="x" if held_key(s) else "5"
    return key


def messages(game,index):
    event=read(game,index)
    if event is None:return None
    s=game["decisions"][index]["state"];route=cover(s,event)
    if route is None:return None
    from concession_risk import messages as ordinary
    baseline=ordinary(game,index)[1]["content"].split("preference is ")[1][0]
    if baseline==route:return None
    phase=event[0]
    cue=("A teammate is close to the winger. An inside runner could receive next." if phase=="before" else
         "The ball is travelling in from the wing. An opponent is moving onto its path.")
    motion=KEY_TO_ACTION[route].replace("_"," ")
    text=(f"{cue} @ is one of the closest markers. {route}={motion} to cover the runner goal-side | "
          f"{baseline}={KEY_TO_ACTION[baseline].replace('_',' ')}")
    return [dict(role="system",content=game["features"]["inside_runner"]["system"]),dict(role="user",content=text)]
