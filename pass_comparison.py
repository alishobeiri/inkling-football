"""Attach counterattack risk and attacking return to the pass choices Inkling already sees."""
import re

from opponent_receiver import weights
from pass_counter_risk import GUIDE,POWER,pass_facts,predictions,ready


def likelihood(p):
    if p<.02:
        return "rare"
    if p<.08:
        return "low"
    if p<.20:
        return "moderate"
    return "high"


def briefing(game,i):
    from player_context import KEY_TO_ACTION,messages_at
    rows=game["decisions"]
    if not ready(rows,i):
        return None
    fs=game["features"].copy()
    cfg=fs.pop("pass_comparison")
    g=dict(game,features=fs)
    original=messages_at(g,i)[1]["content"]
    keys=re.findall(r"(?:^|\s)([^\s=]+)=",original)
    if len(keys)!=2 or len(set(keys))!=2 or not all(k in KEY_TO_ACTION for k in keys):
        return None
    passes=[k for k in keys if k in POWER]
    if not passes:
        return None
    model=weights(cfg["path"],cfg["sha256"])
    forecasts={}
    for k in passes:
        x,f=pass_facts(rows,i,k)
        lose,danger,attack=map(float,predictions(x,model))
        forecasts[k]=(lose,danger,attack,f)
    if max(v[1] for v in forecasts.values())<cfg["threshold"]:
        return None
    other=next((k for k in keys if k not in passes),None)
    if other and "preference is " not in original and other=="5" and "carry" not in original:
        return None
    choice=None
    if len(passes)==2:
        low,high=sorted(passes,key=lambda k:forecasts[k][1])
        low_loss,low_risk,low_attack,_=forecasts[low]
        high_loss,high_risk,high_attack,_=forecasts[high]
        if high_risk-low_risk<.025 and abs(high_attack-low_attack)<.04:
            return None
        if low_risk+.025<=high_risk and low_attack+.035>=high_attack and low_loss<=high_loss+.08:
            choice=low
        elif high_attack>=low_attack+.10 and high_attack-low_attack>=2*(high_risk-low_risk):
            choice=high
    facts=[]
    for k in keys:
        action=KEY_TO_ACTION[k].replace("_"," ")
        if k in forecasts:
            loss,risk,attack,f=forecasts[k]
            lane="blocked" if f["lane"]<2 else "narrow" if f["lane"]<4 else "open"
            room="marked" if f["room"]<3.5 else "free"
            loss_level="high" if loss>=.65 else "moderate" if loss>=.35 else "low"
            facts.append(f"{k}={action}, {lane} lane, {room} target, turnover {loss_level}, "
                         f"dangerous counter {likelihood(risk)}, attack in their box {likelihood(attack)}")
        else:
            # Keep the tactical meaning of a movement choice already in the menu.
            meaning=original.split(k+"=",1)[1].split(" | ")[0].split(". Alternative ")[0].rstrip(".")
            facts.append(f"{k}={meaning}")
    compare="High counter risk means the other team could win the ball and reach our box on the same attack. "
    if cfg["mode"]=="ranked" and choice:
        compare+=f"On balance the passing forecast favors {choice}. "
    return compare+" | ".join(facts),tuple(keys),dict(favored=choice,pair=len(passes)==2)


def messages(game,i):
    cue=briefing(game,i)
    if cue:
        return [dict(role="system",content=game["features"]["pass_comparison"]["system"]),dict(role="user",content=cue[0])]
