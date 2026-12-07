"""Context experiments for immediate finishes, defensive recoveries and score-aware possession."""
from math import hypot
from decision_menu import options
from tactical_context import direction, xy


def report(state, features):
    desc, choices = options(state)
    n = state["active"]
    me = xy(state["ours"][n])
    ball = xy(state["ball"])
    team,holder = state["possession"]
    gap = hypot(ball[0]-me[0],ball[1]-me[1])
    opponents = [xy(p) for i,p in enumerate(state["theirs"]) if state["theirs_active"][i]]
    nearest = min((hypot(x-ball[0],y-ball[1]) for x,y in opponents),default=2)
    keeper = state["ours_roles"][n]==0
    vx,vy = xy(state["ball_direction"])
    shooting = me[0] > features.get("finish_x",1.1) and abs(me[1]) < features.get("finish_y",.25)
    if features.get("keeper") and keeper and team!=0 and ball[0]<-.60 and vx<-.010:
        cross = max(-.066,min(.066,ball[1]+vy*min(18,max(0,(me[0]-ball[0])/vx))))
        shift = cross-me[1]
        key = "x" if abs(shift)<.012 else "2" if shift>0 else "8"
        desc = "Keeper facing an incoming shot"
        choices = [(key,"cover the shot's crossing point"),(direction(ball,me),"charge ball")]
    elif features.get("keeper") and keeper and team==0 and holder==n and me[0]<-.65:
        desc = "Keeper in possession under pressure" if nearest<.12 else "Keeper in possession"
        choices = ([("l","long distribution upfield"),("p","short pass")] if "right" in state["sticky"] else
                   [("6","face upfield"),("s","clear immediately toward their goal")])
    elif team==0 and holder==n and not desc.startswith("Our "):
        if shooting and not any(label=="shoot at goal" for _,label in choices):
            desc = desc.replace("outside shooting range","shooting range")
            choices = [("s","shoot at goal")]+[(k,l) for k,l in choices if k!="s"]
        if me[0] > features.get("direct_from",1.1):
            bearing = "6" if me[0]<.66 else direction((.93,0),me)
            choices = [(bearing if label=="carry through open lane" else k,label) for k,label in choices]
        if features.get("cross") and me[0]>.72 and abs(me[1])>.20 and any(
            i!=n and on and p[0]>.57 and abs(xy(p)[1])<.19 for i,(p,on) in enumerate(zip(state["ours"],state["ours_active"]))):
            choices.append(("h","cross to central teammate"))
        if features.get("protect_lead") and state["score"][0]>state["score"][1] and state["steps_left"]<1200:
            desc += ", protecting lead"
    elif (features.get("first_touch") and team==-1 and shooting and gap<.066 and state["ball"][2]<1.25
          and nearest>gap*.85 and not desc.startswith("Our ")):
        desc = "First to loose ball in shooting range"
        choices = [("s","shoot at goal")]+choices
    elif features.get("screen_pass") and team==-1 and vx<-.012 and ball[0]<.28 and desc=="Loose ball":
        target = (max(-.96,ball[0]+vx*9), max(-.63,min(.63,ball[1]+vy*9)))
        ours = hypot(target[0]-me[0],target[1]-me[1])
        their = min((hypot(x-target[0],y-target[1]) for x,y in opponents),default=2)
        if their+.045<ours:
            desc="Defending, beaten to their incoming pass"
            goal_side=direction((target[0]-.075,target[1]*.89),me)
            choices=[(goal_side,"cover route to our goal")]+choices
    if features.get("explicit_sprint") and any(k=="r" for k,_ in choices) and team!=0:
        choices=[(k,"accelerate now: far, aligned, sprint off" if k=="r" else label) for k,label in choices]
    grouped={}
    for k,label in choices:
        grouped.setdefault(k,[]).append(label)
    return desc + ". " + " | ".join(f"{k}={' and '.join(labels)}" for k,labels in grouped.items())
