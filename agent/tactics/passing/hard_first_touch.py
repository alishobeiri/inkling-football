"""Read a contested low ball in our half before turning upfield or releasing a pass."""
from math import dist, hypot

from defensive_switch import SWITCH_RULES
from pass_release_routes import route
from passing_targets import held_key
from phase_controls import keys_for
from protected_pass import turn
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from tactical_context import direction

SYSTEM = ("You control @. Our goal is left. A contested first touch can come straight back to the opponent. "
          "Read the ball's travel and the nearest challenger's approach. Choose a first touch into space, "
          "or release to visible support when the lane is open. " + SWITCH_RULES + " Choose one displayed button." + MENU_SUFFIX)
LABELS = keys_for(False, True)


def situation(rows, i, key):
    if i==0:return
    s=rows[i]["state"];n=s["active"];side,owner=s["possession"]
    if (n<=0 or s["mode"]!="normal" or s["score"][1] or not -.95<s["ball"][0]<-.035 or
            s["ball"][2]>1.3 or key not in LABELS or side==1 or side==0 and owner!=n):
        return
    prev=rows[i-1]["state"]
    if prev["mode"]!="normal" or prev["score"]!=s["score"]:return
    ball=metres(s["ball"]);me=metres(s["ours"][n])
    velocity=metres(s["ours_direction"][n]);speed=hypot(*velocity)
    bv=metres(s["ball_direction"])
    if side==0:
        if prev["possession"]==[0,n]:return
        phase="receipt"
    else:
        if dist(me,ball)>3.2:return
        arrival=(ball[0]+2*bv[0],ball[1]+2*bv[1])
        if dist((me[0]+2*velocity[0],me[1]+2*velocity[1]),arrival)>2.0:return
        phase="approach"
    opponents=[(dist(metres(p),ball),j) for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if on]
    if len(opponents)<2:return
    (gap,rival),(other_gap,_)=sorted(opponents)[:2]
    if gap>3.5:return
    opp=metres(s["theirs"][rival]);ov=metres(s["theirs_direction"][rival])
    head=held_key(s)
    away=turn(s)
    opts={"usual":key}
    if away:opts["space"]=away
    if speed>=.15:opts["stride"]=direction((me[0]+velocity[0],me[1]+velocity[1]),me)
    # GRF's dribble button can cancel a sprint and reduce the size of the next touch.
    if "dribble" not in s["sticky"]:opts["close"]="d"
    if "sprint" in s["sticky"]:opts["ease"]="R"
    passing=route(s,head,"p") if head and sum(s["ours_active"])>1 else None
    if passing and not passing["offside"] and passing["shirt"]>0:opts["pass"]="p"
    if head in ("3","6","9") and me[0]<-20:opts["clear"]="h"
    if len(set(opts.values()))<2:return
    dx,dy=opp[0]-me[0],opp[1]-me[1]
    rel=(ov[0]-velocity[0],ov[1]-velocity[1])
    t=min(4,max(0,-(dx*rel[0]+dy*rel[1])/max(.01,rel[0]**2+rel[1]**2)))
    miss=hypot(dx+t*rel[0],dy+t*rel[1])
    last=next((r["state"]["possession"][0] for r in reversed(rows[max(0,i-18):i])
               if r["state"]["possession"][0]>=0),-1)
    x=[me[0],abs(me[1]),gap,other_gap,dist(me,ball),speed,hypot(*bv),dx,abs(dy),miss,
       int(last==1),int("sprint" in s["sticky"]),int(key in "plhs"),int(key=="6"),
       passing["lane"] if passing else 0,passing["room"] if passing else 0,
       int(phase=="receipt"),int(key==away)]
    return dict(phase=phase,opts=opts,x=x,shirt=n,rival=rival,head=head,passing=passing,
                ball=ball,gap=gap,speed=speed,velocity=velocity,relative=(dx,dy),miss=miss)


def estimate(x,model):
    return model["bias"]+sum(w*max(-3,min(3,(v-m)/s)) for v,m,s,w in
                             zip(x,model["mean"],model["scale"],model["weights"],strict=True))


def best(f,cfg):
    options=f["opts"];key=options["usual"];value=cfg["threshold"];selected=None
    for name,model in cfg["models"].get(f["phase"],{}).items():
        if name in options and options[name]!=key:
            score=estimate(f["x"],model)
            if score>value:value,selected=score,name
    return selected


def choice(rows,i,key,cfg):
    f=situation(rows,i,key)
    if not f or f["phase"] not in cfg["phases"]:return
    if any(r.get("target_comparison",{}).get("hard_first_touch") for r in rows[max(0,i-12):i]):return
    name=best(f,cfg)
    if name is None:return
    alt=f["opts"][name]
    label=lambda k:LABELS[k].replace("_"," ")
    mode="Ball still loose" if f["phase"]=="approach" else "First frame of possession"
    dx,dy=f["relative"]
    descriptions={"space":"move into the most open nearby lane","stride":"keep your current running direction",
                  "close":"take a close dribbling touch","ease":"ease off sprint","pass":"short pass along your current heading",
                  "clear":"loft upfield out of pressure"}
    s=rows[i]["state"]
    ball_dx,ball_dy=metres(s["ball_direction"])
    text=(f"{mode}. @ #{f['shirt']}, ball {f['ball'][0]+54.4:.0f} m from our end line. "
          f"Score {s['score'][0]}-{s['score'][1]}. Ball travel over 0.2 s at current velocity: "
          f"{2*ball_dx:+.1f} m right, {2*ball_dy:+.1f} m down. "
          f"Opponent #{f['rival']} is {f['gap']:.1f} m from the ball, "
          f"{abs(dx):.1f} m {'ahead of' if dx>=0 else 'behind'} you and {abs(dy):.1f} m {'below' if dy>=0 else 'above'} you. "
          f"If both runners keep course, closest separation within 0.4 s is {f['miss']:.1f} m. ")
    p=f["passing"]
    if p:
        risk=", offside risk" if p["offside"] else ""
        text+=f"Short pass projects to #{p['shirt']} ({p['role']}{risk}), {p['gain']:+.0f} m upfield, {p['lane']:.0f} m lane clearance, {p['room']:.0f} m room at receipt. "
    options=[f"{key}={label(key)}",f"{alt}={label(alt)} to {descriptions[name]}"]
    if (rows[i]["state"]["steps_left"]+f["shirt"])%2:options.reverse()
    return text+" | ".join(options),dict(hard_first_touch=f["phase"],original=key,move=alt,kind=name)
