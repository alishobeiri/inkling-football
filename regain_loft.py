"""Recognize contested regains where the reference player would try to lift the ball out."""
from math import dist,exp

from central_regain import regain
from demonstration_context import measurements
from demonstration_scout import scores,weights
from passing_targets import held_key
from player_context import ACTION_KEYS
from tactical_context import xy
from turnover_steps import VECTORS


def vector(game,i):
    rows=game["decisions"]
    s=rows[i]["state"]
    n=s["active"]
    me=xy(s["ours"][n])
    side=1 if me[1]>=0 else -1
    rival=min((j for j,on in enumerate(s["theirs_active"]) if on),key=lambda j:dist(me,xy(s["theirs"][j])))
    ball=xy(s["ball"])
    opp=xy(s["theirs"][rival])
    v=xy(s["ours_direction"][n])
    w=xy(s["theirs_direction"][rival])
    u=xy(s["ball_direction"])
    h=VECTORS.get(held_key(s),(0.,0.))
    cfg=game["features"]["demonstration_scout"]
    prior=scores(measurements(s,rows[max(0,i-4):i]),weights(cfg["path"],cfg["sha256"]))
    leading=max(prior)
    return [me[0]*54.4,abs(me[1])*54.4,(ball[0]-me[0])*54.4,(ball[1]-me[1])*side*54.4,s["ball"][2],
            (opp[0]-me[0])*54.4,(opp[1]-me[1])*side*54.4,v[0]*54.4,v[1]*side*54.4,
            w[0]*54.4,w[1]*side*54.4,u[0]*54.4,u[1]*side*54.4,s["ball_direction"][2],
            h[0],side*h[1],*[float(prior[ACTION_KEYS.index(a)]-leading) for a in ("h","l","p","6","5")]]


def forecast(game,i,cfg):
    v=vector(game,i)
    z=sum(w*max(-5,min(5,(x-m)/sd)) for x,m,sd,w in zip(v,cfg["mean"],cfg["scale"],cfg["weights"]))
    return 1/(1+exp(-max(-30,min(30,z+cfg["bias"]))))


def briefing(game,i):
    from phase_controls import keys_for,options
    from player_context import messages_at
    from sampling_protocol import displayed_keys
    rows=game["decisions"]
    facts=regain(rows,i)
    if not facts:
        return None
    cfg=game["features"]["regain_loft"]
    if forecast(game,i,cfg["estimate"])<.55:
        return None
    base=game["features"].copy()
    del base["regain_loft"]
    standard=messages_at(dict(game,features=base),i)[-1]["content"]
    controls=keys_for(*options(base))
    labels={k:controls[k].replace("_"," ") for k in displayed_keys(standard,controls)}
    labels["h"]="lift the ball over the immediate challenge"
    f=rows[i]["state"]
    head=held_key(f)
    facing="No direction held" if head is None else "Current aim "+controls[head].replace("_"," ")
    line=(f"Central recovery in our half. Their #{facts['opponent']} is {facts['gap']:.1f} m away. "
          f"{facing}. A strong player often lofted the ball from similar positions. ")
    order=list(labels)
    if (f["active"]+f["steps_left"])%2:
        order.reverse()
    return line+" | ".join(f"{k}={labels[k]}" for k in order),tuple(order)


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["regain_loft"]["system"]),dict(role="user",content=cue[0])]
