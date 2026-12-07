"""Describe visible football situations using field measurements selected from match demonstrations."""
from math import hypot

from passing_targets import held_key
from tactical_context import KEYS, lane_gap, xy


SCALE = 54.4
TACTICS = ("You play @ for one native tick. Attack right. Read the field conditions and choose one "
           "button from all 19 controls. Keypad 7/8/9 goes up-left/up/up-right, 4/6 left/right, "
           "1/2/3 down-left/down/down-right, 5 holds. p short pass, l long ground pass, h lofted pass, "
           "s shoot, r sprint, R release sprint, d dribble, D release dribble, t slide, x release direction. "
           "Movement and sprint stay held. Score and prevent goals.")


def measurements(s, history):
    n = s["active"]
    team,owner = s["possession"]
    ours = [xy(p) for p in s["ours"]]
    theirs = [xy(p) for p in s["theirs"]]
    x,y = ours[n]
    bx,by = xy(s["ball"])
    vx,vy = xy(s["ball_direction"])
    mx,my = xy(s["ours_direction"][n])
    opponents = [p for i,p in enumerate(theirs) if s["theirs_active"][i]]
    nearest = sorted(opponents,key=lambda p:hypot(p[0]-x,p[1]-y))
    ox,oy = nearest[0]
    team_field = [p for i,p in enumerate(ours) if i not in (0,n) and s["ours_active"][i]]
    receiver = min(team_field,key=lambda p:hypot(p[0]-x,p[1]-y))
    offside = max(bx,0,sorted(p[0] for p in opponents)[-2])
    options = [p for p in team_field if x+.035<p[0]<=offside+.002]
    def value(p):
        return (.45*(p[0]-x) + min(.24,lane_gap((x,y),p,opponents))
                - .22*hypot(p[0]-x,p[1]-y))
    target = max(options,key=value) if options else receiver
    near_ball = min(hypot(ax-bx,ay-by) for ax,ay in team_field)
    same = [r for r in reversed(history) if r["state"]["score"]==s["score"]]
    last_keys = [r.get("reply","") for r in same]
    facts = {}
    def meters(name,val):
        facts[name] = round(val*SCALE,2)
    facts.update({"we own ball":team==0, "opponent owns ball":team==1, "@ owns ball":team==0 and owner==n,
                  "@ is goalkeeper":n==0, "open play":s["mode"]=="normal",
                  "sprint held":"sprint" in s["sticky"], "dribble held":"dribble" in s["sticky"]})
    for mode in ("corner","free_kick","goal_kick","throw_in","penalty","kickoff"):
        facts[mode.replace("_"," ")] = s["mode"]==mode
    for name,val in (("@ upfield from centre",x),("@ below centre",y),("ball upfield from centre",bx),
                     ("ball below centre",by),("ball ahead of @",bx-x),("ball below @",by-y),
                     ("distance from @ to ball",hypot(bx-x,by-y)),("ball forward speed",vx),
                     ("ball downward speed",vy),("ball ahead of @ in four ticks",bx+4*vx-x-4*mx),
                     ("ball below @ in four ticks",by+4*vy-y-4*my),("@ forward speed",mx),("@ downward speed",my),
                     ("defender ahead of @",ox-x),("defender below @",oy-y),
                     ("nearest defender distance",hypot(ox-x,oy-y)),("next defender distance",hypot(nearest[1][0]-x,nearest[1][1]-y)),
                     ("keeper off line",1-theirs[0][0]),("their keeper below @",theirs[0][1]-y),
                     ("distance to their goal",hypot(1-x,y)),("distance to our goal",hypot(1+x,y)),
                     ("goalward lane clearance",min(.4,lane_gap((x,y),(1,0),opponents[1:]))),
                     ("receiver ahead of @",target[0]-x),("receiver below @",target[1]-y),
                     ("receiver lane clearance",min(.4,lane_gap((x,y),target,opponents))),
                     ("nearest teammate to ball",near_ball),("our keeper off line",1+ours[0][0])):
        meters(name,val)
    facts["ball height"] = round(s["ball"][2],2)
    facts["forward receiver available"] = bool(options)
    held = held_key(s)
    for key in KEYS:
        facts["direction held "+key] = key==held
    for key,word in (("s","shot"),("h","loft"),("p","short pass"),("l","long pass")):
        facts["last button "+word] = bool(last_keys) and last_keys[0]==key
        facts[word+" in last four ticks"] = key in last_keys[:4]
    return facts


def leaf(facts, tree):
    node = 0
    while tree["left"][node] >= 0:
        key = tree["fields"][tree["feature"][node]]
        node = (tree["left"] if facts[key]<=tree["threshold"][node] else tree["right"])[node]
    return node


def messages(game,index):
    rows = game["decisions"]
    tree = game["features"]["demonstration_context"]
    facts = measurements(rows[index]["state"],rows[max(0,index-4):index])
    text = tree["descriptions"][str(leaf(facts,tree))]
    return [{"role":"system","content":game["system_prompt"]},{"role":"user","content":text}]
