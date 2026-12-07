"""Show an own-goal trajectory before a deep defender commits to a kick."""
from passing_targets import held_key
from tactical_context import xy

GUIDE=("Our goal is on the left. A defender who has just collected the ball can still be moving "
       "toward our goal even after a new direction is held. If the clearance could go across our own "
       "goal line, turn toward the touchline or upfield before striking. Choose one native button.")
KICKS={"h":"lofted pass","p":"short pass","l":"long pass","s":"shot"}


def risk(s,width,depth):
    n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n]:
        return None
    bx,by=xy(s["ball"]);d=(1+bx)*54.4;y=by*54.4
    if not 0<d<=depth or abs(y)>17:
        return None
    # Project the observed first touch and body motion onto the goal line.
    # The native game reports velocity, not a separate facing-angle sensor.
    for v in (s["ours_direction"][n],s["ball_direction"]):
        vx,vy=xy(v)
        if vx<-.003 and abs(y-d*vy/vx)<=width:
            return "motion"
    if held_key(s)=="4" and abs(y)<=width:
        return "heading"
    return None


def text(reason,wide,kick):
    issue=("Your present motion points across our goal line near the goalmouth." if reason=="motion" else
           "Your held direction points across our own goal line near the goalmouth.")
    side="upper" if wide=="9" else "lower"
    return (f"@ has the ball deep in our half. {issue} {wide}=turn upfield toward the {side} touchline | "
            f"6=turn straight upfield | {kick}=play the {KICKS[kick]} immediately")


def messages(game,index):
    from concession_risk import messages as usual
    s=game["decisions"][index]["state"];cfg=game["features"]["clearance_heading"]
    reason=risk(s,cfg["width"],cfg["depth"])
    if reason is None:return None
    ordinary=usual(game,index);preferred=ordinary[-1]["content"].split("preference is ")[1][0]
    if preferred not in KICKS:return ordinary
    wide="9" if s["ball"][1]<0 else "3"
    return [dict(role="system",content=cfg["system"]),dict(role="user",content=text(reason,wide,preferred))]
