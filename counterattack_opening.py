"""Read the first defensive action after losing possession in the attacking half."""
from math import dist

from defensive_switch import SWITCH_RULES
from opponent_receiver import NO_PASS, encode, probabilities, weights
from passing_targets import held_key
from phase_controls import keys_for
from sampling_protocol import DELIBERATION, MENU_SUFFIX
from short_pass_projection import projected
from shot_preparation import metres
from tactical_context import direction
from turnover_steps import VECTORS

SYSTEM = ("You control @. Our goal is on the left. Their player has just won the ball. "
          "Cut off the first forward pass when you can reach its path. If the carrier is exposed, "
          "challenge the next touch. A switch asks the game to select an outfielder. "
          "Compare the two actions using the matched-replay estimates. " + SWITCH_RULES + " " + DELIBERATION + MENU_SUFFIX)
READ_SYSTEM = ("You control @ and defend the goal on the left. We just lost possession upfield. "
               "If a teammate can engage the ball, close the dangerous passing lane. If you can reach the "
               "carrier's next touch, challenge while support recovers. A switch asks the game to choose "
               "a defender. Read the actual positions and select one button. " + SWITCH_RULES + " " + DELIBERATION + MENU_SUFFIX)
LABELS = keys_for(False, True)


def opening(rows, i):
    s = rows[i]["state"]
    team, carrier = s["possession"]
    if i == 0 or s["mode"] != "normal" or team != 1 or not s["active"] or not carrier:
        return False
    if rows[i-1]["state"]["possession"][0] == 1:
        return False
    for j in range(i-1, max(-1, i-50), -1):
        z = rows[j]["state"]
        if z["score"] != s["score"] or z["mode"] != "normal":
            return False
        if z["possession"][0] != -1:
            return z["possession"][0] == 0 and z["ball"][0] > 0
    return False


def describe(s, key, model):
    n = s["active"]
    carrier = s["possession"][1]
    ball = metres(s["ball"])
    me = projected(s, "ours", n, 2)
    touch = projected(s, "theirs", carrier, 3)
    proba = probabilities(*encode(s), weights(model["path"], model["sha256"]))
    line = min(0, ball[0], sorted(metres(p)[0] for p,on in zip(s["ours"],s["ours_active"]) if on)[1])
    receivers = [(float(proba[j]), j, projected(s, "theirs", j, 5)) for j,on in enumerate(s["theirs_active"])
                 if on and j not in (0, carrier) and line <= metres(s["theirs"][j])[0] < ball[0]-1]
    target = max(receivers, default=None)
    own = {j:projected(s,"ours",j,2) for j,on in enumerate(s["ours_active"]) if j and on}
    nearest = min(own, key=lambda j:dist(own[j],touch))
    help_gap = min(dist(p,touch) for j,p in own.items() if j!=n)
    gap = dist(me,touch)
    if gap>30:
        return
    press = direction(touch,me)
    options = {"usual":key, "switch":"w"}
    if press!="5":
        options["challenge"] = press
    if gap<=4 and s["ball"][2]<1:
        options["tackle"] = "t"
    probability, shirt, lane, gain = 0., -1, 30., 0.
    if target:
        probability,shirt,end = target
        dx,dy = end[0]-touch[0],end[1]-touch[1]
        length = max(.1,dist(touch,end))
        # Screen the path from the carrier side, allowing room for a delayed pass.
        along = min(.75,max(min(.4,3/length),((me[0]-touch[0])*dx+(me[1]-touch[1])*dy)/(length*length)))
        point = touch[0]+along*dx,touch[1]+along*dy
        lane = dist(me,point)
        gain = touch[0]-end[0]
        screen = direction(point,me) if lane>1 else ("x" if held_key(s) else "5")
        if lane<=12 and probability>=.045:
            options["screen"] = screen
    speed = metres(s["ours_direction"][n])
    carrier_speed = metres(s["theirs_direction"][carrier])
    base_heading = VECTORS.get(key,VECTORS.get(held_key(s),(0,0)))
    vx,vy = (touch[0]-me[0])/max(.1,gap),(touch[1]-me[1])/max(.1,gap)
    x=[ball[0],abs(ball[1]),s["ball"][2],gap,help_gap,me[0]-touch[0],abs(me[1]-touch[1]),lane,gain,
       probability,float(proba[NO_PASS]),speed[0],speed[0]*vx+speed[1]*vy,carrier_speed[0],
       base_heading[0]*vx+base_heading[1]*vy,float("sprint" in s["sticky"]),float(nearest==n),
       float(n in (1,2,3,4)),float(key=="w"),float(key=="t")]
    return dict(x=x,options=options,receiver=shirt,carrier=carrier,nearest=nearest,gap=gap,lane=lane,
                help_gap=help_gap, probability=probability)


def predicted(features, model):
    z=[max(-3,min(3,(v-m)/d)) for v,m,d in zip(features,model["mean"],model["scale"],strict=True)]
    return model["bias"]+sum(w*v for w,v in zip(model["weights"],z,strict=True))


def ranked(read, models, threshold):
    best="usual"
    advantage=threshold
    for name,model in models.items():
        opts=read["options"]
        if name not in opts or opts[name]==opts["usual"]:
            continue
        estimate=predicted(read["x"],model)
        if estimate>advantage:
            best,advantage=name,estimate
    return best,advantage


def danger_features(s, facts):
    x,y=metres(s["ball"])
    def behind(team):
        return [projected(s,team,j,3) for j,on in enumerate(s[team+"_active"]) if on and j and
                projected(s,team,j,3)[0]<x]
    defenders=behind("ours");attackers=behind("theirs")
    return [x,abs(y),*facts["x"][2:],len(defenders),len(attackers),
            sum(abs(p[1])<15 for p in defenders),sum(abs(p[1])<15 for p in attackers),
            min((p[0] for p in defenders),default=x),min((p[0] for p in attackers),default=x)]


def high_danger(s, facts, model):
    from math import log
    v=danger_features(s,facts)[:model["size"]]
    score=model["intercept"]+sum(w*max(-3,min(3,(a-m)/d)) for a,m,d,w in
                                  zip(v,model["mean"],model["scale"],model["weights"],strict=True))
    threshold=model["threshold"]
    return score>=log(threshold/(1-threshold))


def choice(rows,i,key,cfg):
    if not opening(rows,i):
        return
    facts=describe(rows[i]["state"],key,cfg["receiver"])
    if not facts:
        return
    if cfg.get("danger") and not high_danger(rows[i]["state"],facts,cfg["danger"]):
        return
    if cfg.get("mode")=="read":
        s=rows[i]["state"]
        opts={key:LABELS[key].replace("_"," ")}
        routes=facts["options"]
        if "screen" in routes:
            opts[routes["screen"]]=f"screen pass to their #{facts['receiver']}"
        if "challenge" in routes:
            opts[routes["challenge"]]="close the carrier's next touch"
        if facts["help_gap"]+2<facts["gap"] and facts["nearest"]!=s["active"]:
            opts["w"]="switch to an outfielder chosen by the game"
        if len(opts)==1:
            return
        buttons=sorted(opts,reverse=bool((s["steps_left"]+s["active"])%2))
        text=(f"Their #{facts['carrier']} won the ball. @ #{s['active']} is {facts['gap']:.1f} m "
              f"from their projected next touch. Closest other outfielder is {facts['help_gap']:.1f} m away. ")
        if "screen" in routes:
            text+=(f"The most likely forward pass is to #{facts['receiver']} "
                   f"({100*facts['probability']:.0f}% of all outcomes). @ is {facts['lane']:.1f} m from its lane. ")
        return text+" | ".join(f"{b}={opts[b]}" for b in buttons),dict(counterattack="start",
            original=key,buttons=buttons,receiver=facts["receiver"])
    name,advantage=ranked(facts,cfg["models"],cfg["threshold"])
    if name=="usual":
        return
    move=facts["options"][name]
    description={"screen":f"block their first pass to #{facts['receiver']}",
                 "challenge":"close their next touch", "tackle":"slide to challenge the ball", "switch":"request a defender switch"}
    options=[f"{move}={description[name]}",f"{key}={LABELS[key].replace('_',' ')}"]
    if rows[i]["state"]["steps_left"]%2:
        options.reverse()
    text=(f"We lost possession upfield. Their #{facts['carrier']} has the ball. @ is projected "
          f"{facts['gap']:.1f} m from the carrier's next touch. Our closest outfielder is #{facts['nearest']}. ")
    if facts["receiver"]>=0:
        text+=f"The most likely forward outlet is #{facts['receiver']} ({100*facts['probability']:.0f}% of all outcomes). "
    text+=f"In similar replays the estimate favors {description[name]} over the next four seconds. "
    return text+" | ".join(options),dict(counterattack="start",original=key,move=move,rank=name)
