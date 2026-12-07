"""Estimate offside risk at an open-play pass request from the visible runs and defensive line."""
from math import dist, hypot
from moving_offside import projection
from onside_passing import POWER,margin
from passing_targets import held_key,receivers,receiver_on_heading
from tactical_context import xy
from turnover_steps import VECTORS

def initial_request(rows,i):
    s=rows[i]["state"]
    if s["mode"]!="normal" or s["possession"]!=[0,s["active"]] or sum(s["theirs_active"])<2:return False
    for j in range(i-1,max(-1,i-17),-1):
        r=rows[j];z=r["state"]
        if (z["score"]!=s["score"] or z["mode"]!="normal" or z["active"]!=s["active"]
                or z["possession"] not in (s["possession"],[-1,-1])):break
        if r.get("reply") in (*POWER,"s"):return False
    return True

def facts(rows,i,key):
    s=rows[i]["state"];n=s["active"];head=held_key(s)
    origin=xy(s["ours"][n])
    tx=receivers(s,rows[i-1]["state"] if i else None)
    rivals=[xy(p) for p,a in zip(s["theirs"],s["theirs_active"]) if a]
    players=[j for j,on in enumerate(s["ours_active"]) if on and j!=n]
    now={j:margin(s,j) for j in players}
    later={j:projection(s,j,7) for j in players}
    run=max(players,key=lambda j:later[j])
    aim=VECTORS.get(head,(0,0))
    vec=[int(key==k) for k in POWER]+[int(n==0),origin[0]*54.4,abs(origin[1])*54.4,
            min(dist(origin,p) for p in rivals)*54.4,aim[0],aim[1]*(1 if origin[1]>=0 else -1),
            max(now.values()),later[run],sum(v>0 for v in now.values()),sum(v>-1 for v in later.values())]
    for j in (run,receiver_on_heading(*tx,head,POWER[key])[0] if head else run):
        x,y=xy(s["ours"][j]);dx=x-origin[0];dy=y-origin[1]
        align=(dx*aim[0]+dy*aim[1])/max(.01,hypot(dx,dy)*max(.01,hypot(*aim)))
        vec.extend([now[j],later[j],dx*54.4,abs(dy)*54.4,align,min(dist((x,y),q) for q in rivals)*54.4])
    return [round(float(v),4) for v in vec]

def log_odds(vector,model):
    score=model["bias"]
    for node in model["trees"]:
        while isinstance(node,list):
            dim,cut,left,right=node
            node=left if vector[dim]<=cut else right
        score+=node
    return score

from sampling_protocol import MENU_SUFFIX
SYSTEM=("You control @. We attack right. A runner in their half must be level with or behind the ball or "
        "the second-last opponent when a teammate touches the pass. A legal runner can go beyond the "
        "line before receiving. Choose a different route when the pass risks offside. "
        "Choose one displayed button."+MENU_SUFFIX)

def briefing(game,i):
    from decision_menu import options as pitch_options
    from offside_guard import onside_outlet
    from phase_controls import keys_for,options
    from player_context import messages_at
    from sampling_protocol import displayed_keys
    rows=game["decisions"]
    if not initial_request(rows,i):return None
    fs=game["features"].copy()
    cfg=fs.pop("offside_attempt")
    s=rows[i]["state"]
    ordinary=messages_at(dict(game,features=fs),i)[1]["content"]
    keys=displayed_keys(ordinary,keys_for(*options(fs)))
    kicks=keys.keys() & POWER.keys()
    if not kicks:return None
    risk={k for k in kicks if log_odds(facts(rows,i,k),cfg["model"])>=cfg["cut"]}
    if not risk:return None
    usual=ordinary.split("preference is ",1)[1][0] if "preference is " in ordinary else next(iter(keys))
    labels={k:v.replace("_"," ") for k,v in keys.items() if k not in risk}
    if s["active"]:
        movement=next((k for k,v in pitch_options(s)[1] if v=="carry through open lane"),None)
        if movement:labels[movement]="carry into the open lane"
        pitch=receivers(s,rows[i-1]["state"] if i else None)
        outlet=onside_outlet(s,pitch)
        if outlet:
            _,aim,n=outlet
            if aim!=held_key(s):
                labels[aim]=f"turn toward supporting #{n}, currently onside"
            elif "p" not in risk:
                labels["p"]=f"short pass toward supporting #{n}, currently onside"
    labels.setdefault("5","keep current controls and recheck the run")
    advice="Similar passes from this shape drew offside whistles. "
    return advice+" | ".join(f"{k}={v}" for k,v in labels.items()),usual,tuple(labels)

def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["offside_attempt"]["system"]),dict(role="user",content=cue[0])]
