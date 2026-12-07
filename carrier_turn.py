"""Describe a defender's movement relative to the carrier, the goal and a proposed turn."""
from math import dist

import numpy as np

from passing_targets import held_key
from tactical_context import KEYS, direction, xy
from turnover_steps import VECTORS


def close_duel(f):
    return 1 <= f["active"] <= 10 and f["active"] <= f["nearest"]+3


def kinematics(s):
    n = s["active"]
    c = s["possession"][1]
    def metres(p):
        x,y = xy(p)
        return x*54.4,y*54.4
    def difference(a,b):
        return a[0]-b[0],a[1]-b[1]
    ball = metres(s["ball"])
    me = metres(s["ours"][n])
    opponents = [(dist(metres(p),ball),j) for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if on and j!=c and j]
    partner = min(opponents)[1]
    return dict(to_ball=difference(ball,me),goal_from_ball=(-54.4-ball[0],-ball[1]),run=metres(s["ours_direction"][n]),
                carrier_run=metres(s["theirs_direction"][c]),held=VECTORS.get(held_key(s),(0.,0.)),
                keeper=difference(metres(s["ours"][0]),ball),pass_option=difference(metres(s["theirs"][partner]),ball),
                sprint=float("sprint" in s["sticky"]))


def button_inputs(k, f):
    ux,uy = VECTORS[k]
    # A left-right mirror about the long axis of the pitch must not change an outcome estimate.
    sign = -1. if f["goal_from_ball"][1] < 0 else 1.
    features = []
    for field, scale in (("to_ball",6.),("goal_from_ball",20.),("run",.75),("carrier_run",.75),
                         ("held",1.),("keeper",15.),("pass_option",15.)):
        x,y = f[field]
        features.extend((x/scale,y*sign/scale,(x*ux+y*uy)/scale,(x*uy-y*ux)*sign/scale))
    bx,by = f["to_ball"]
    vx,vy = f["carrier_run"]
    myx,myy = f["run"]
    for t in (2,5,8):
        # Inertia matters in the first few tenths. Estimate the separation on a continued
        # approaching run and on the candidate heading, then let native outcomes set their weight.
        tx,ty = bx+t*vx,by+t*vy
        features.append(dist((tx,ty),(myx*min(2,t)+.68*ux*max(0,t-2),myy*min(2,t)+.68*uy*max(0,t-2)))/6)
    return [ux,uy*sign,f["sprint"],*features]


MIRROR = {k:KEYS[-i%8] for i,k in enumerate(KEYS)}


def comparable(f):
    # Reflect the duel so the carrier is consistently on the same side of the defender.
    sign = -1 if f["to_ball"][1] < 0 else 1
    vector = []
    for field,sx,sy in (("to_ball",3.,3.),("run",.5,.5),("carrier_run",.5,.5),
                        ("goal_from_ball",15.,13.),("keeper",11.,9.),("held",2.,2.)):
        x,y = f[field]
        vector.extend((x/sx,sign*y/sy))
    vector.append(f["sprint"]*.5)
    return np.array(vector), sign


def neighbor_scores(motion, table, count, regain_weight):
    x, sign = comparable(motion)
    opened = table["positions"]
    distance = ((opened-x)**2).sum(1)
    nearest = np.argpartition(distance,count-1)[:count]
    scale = max(.10,float(distance[nearest].max())/3)
    w = np.exp(-(distance[nearest]-distance[nearest].min())/scale)
    w /= w.sum()
    scores = w @ (table["value"][nearest]+regain_weight*table["regain"][nearest])
    return scores if sign == 1 else scores[[KEYS.index(MIRROR[k]) for k in KEYS]]


def similar_results(motion,table):
    x, sign = comparable(motion)
    nearby = np.argpartition(((table["positions"]-x)**2).sum(1),23)[:24]
    return {k:(int(table["against"][nearby,KEYS.index(k if sign==1 else MIRROR[k])].sum()),
               int(table["recovered"][nearby,KEYS.index(k if sign==1 else MIRROR[k])].sum())) for k in KEYS}


def briefing(game,i):
    from box_approach import opening
    from opponent_receiver import weights
    from player_context import KEY_TO_ACTION,messages_at
    rows=game["decisions"]
    f=opening(rows,i)
    if f is None or not close_duel(f):
        return None
    config=game["features"]["carrier_turn"]
    features=game["features"].copy()
    del features["carrier_turn"]
    normal=messages_at(dict(game,features=features),i)[-1]["content"]
    if "preference is " not in normal:
        return None
    base=normal.split("preference is ")[1][0]
    if base not in KEYS:
        return None
    s=rows[i]["state"]
    motion=kinematics(s)
    bx,by=motion["to_ball"]
    cx,cy=motion["carrier_run"]
    dx,dy=motion["run"]
    gx,gy=motion["goal_from_ball"]
    future=(bx+5*cx,by+5*cy)
    length=max(1.,dist((0,0),(gx,gy)))
    origin=(dx*1.5,dy*1.5)
    meet=direction(future,origin)
    cover=direction((future[0]+gx*2.5/length,future[1]+gy*2.5/length),origin)
    table=weights(config["path"],config["sha256"])
    probs=neighbor_scores(motion,table,16,0.)
    suggested=KEYS[int(probs.argmax())]
    tags={}
    for k,label in ((base,"usual route"),(meet,"meet their run"),(cover,"get goal-side"),(suggested,"best replay estimate")):
        if k in KEYS:
            tags.setdefault(k,[]).append(label)
    if len(tags)<2:
        return None
    if config["style"] in ("neutral","outcomes"):
        keys=tuple(k for k in KEYS if k in tags)
        known=similar_results(motion,table) if config["style"]=="outcomes" else {}
        options=[]
        for k in keys:
            label=KEY_TO_ACTION[k].replace("_"," ")
            if k in known:
                conceded,regained=known[k]
                label+=f" ({conceded} conceded, {regained} quick regains)"
            options.append(f"{k}={label}")
        prior=(" Each button was tried in the same 24 similar earlier duels. Counts show goals conceded "
               "within ten seconds and recoveries within three seconds." if known else "")
        cover="An outfielder covers the lane to goal." if f["lane"]<=3.5 else "The lane to goal is open."
        status=(f"@ to ball ({bx:+.0f},{by:+.0f}) m. @ moves ({10*dx:+.0f},{10*dy:+.0f}) m/s. "
                f"Their carrier moves ({10*cx:+.0f},{10*cy:+.0f}) m/s. "
                f"Their carrier is {f['depth']:.0f} m from our goal line. {cover}{prior} ")
        return status+" | ".join(options),keys
    options=" | ".join(f"{k}={KEY_TO_ACTION[k].replace('_',' ')} ({', '.join(labels)})" for k,labels in tags.items())
    metric=(f"Ball from @ ({bx:+.0f},{by:+.0f}) m. Their run ({10*cx:+.0f},{10*cy:+.0f}) m/s. "
            f"Our run ({10*dx:+.0f},{10*dy:+.0f}) m/s. Goal is left, +y is down. "
            f"Goal line {f['depth']:.0f} m from ball. Keeper {f['keeper']:.0f} m from ball. ")
    tactical=("Their runner is approaching the box. " +
              ("@ is goal-side. " if f["goal_side"] else "@ is recovering from behind. ") +
              ("An outfielder screens the route. " if f["lane"]<=3.5 else "The shooting lane is open. "))
    text=(metric if config["style"]=="motion" else "")+tactical+options
    return text,tuple(tags)


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["carrier_turn"]["system"]),dict(role="user",content=cue[0])]
