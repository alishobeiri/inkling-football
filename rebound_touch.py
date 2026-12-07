"""Time a defensive first touch from the observed bounce of a goalbound ball."""
from goalbound_reception import read

GUIDE=("You control one outfielder defending the left goal. Time your next touch as the loose "
       "ball bounces: the ball's height and vertical speed tell you when it is playable. Protect "
       "the goalmouth and turn play upfield. Reply with one native button.")


def phase(rows,index,cfg):
    s=rows[index]["state"]
    if read(s,cfg) is None:return None
    z=s["ball"][2];vz=s["ball_direction"][2]
    if cfg["phase"]=="landing":
        return "landing" if z<.27 and vz<-.15 else None
    if not (.25<=z<=1.15 and -.14<=vz<=.15):return None
    # Require an observed low bounce in this uninterrupted loose-ball phase.
    for j in range(index-1,max(-1,index-9),-1):
        old=rows[j]["state"]
        if old["score"]!=s["score"] or old["possession"][0]!=-1 or old["mode"]!="normal":break
        if old["ball"][2]<.30 and old["ball_direction"][2]<-.12 and rows[j+1]["state"]["ball_direction"][2]>0:
            return "apex"
    return None


def text(when,wide):
    if when=="landing":
        return (f"The goalbound ball is about to bounce at @'s feet. @ is running toward our goal. "
                f"h=attempt a first-time clearance | {wide}=angle out toward the wing | 6=turn upfield")
    return (f"The goalbound ball bounced and is near the top of its low arc. @ has one touch to turn away "
            f"from our goal. 6=turn upfield for the next touch | {wide}=turn diagonally out | h=try to clear now")


def messages(game,index):
    cfg=game["features"]["rebound_touch"];rows=game["decisions"];when=phase(rows,index,cfg)
    if when is None:return None
    wide="9" if rows[index]["state"]["ball"][1]<0 else "3"
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text(when,wide))]
