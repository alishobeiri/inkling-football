"""Show the receiver how available actions fared against its usual run on similar past plays."""
from functools import lru_cache
from math import dist

from compare_the_next_touch_under_pressure import GUIDE,carrying_lanes,options,routes
from hard_decision_opportunities import SOURCE
from hard_evals import read
from outlet_pass_intent import pair
from passing_targets import held_key
from reassess_speed_after_braking import reconsider as speed
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT
from shot_preparation import metres


BASE = SOURCE/"receiving-under-pressure/turn-or-ground-pass"
OUT = BASE/"similar-receipts"
SYSTEM = GUIDE.removesuffix(BALANCED_SUFFIX)+(
    " Look at the paired outcomes of the alternative and the usual movement from other matches. "
    "Prioritize keeping a good scoring chance. When scoring outcomes are similar, protect possession "
    "and advance the ball. Counts describe past plays and come from the same starts for both choices."
    +BALANCED_SUFFIX)


def features(e,s):
    usual=e["usual"]
    base=held_key(s) if usual=="5" else usual
    here=metres(s["ours"][s["active"]])
    rivals=[j for j,on in enumerate(s["theirs_active"]) if on]
    nearest=min((metres(s["theirs"][j]) for j in rivals),key=lambda p:dist(here,p))
    dx,dy=nearest[0]-here[0],nearest[1]-here[1]
    ux,uy=UNIT[base]
    lanes=carrying_lanes(s,rivals)
    common=[here[0]/30,abs(here[1])/20,e["gap"]/2,e["moved"]/2,(dx*ux+dy*uy)/2,
            abs(dx*uy-dy*ux)/2,lanes[base]["gain"]/5]
    result={}
    for k in e["buttons"]:
        if k==usual:
            continue
        if k=="p":
            r=routes(s)["p"]
            lane,room=r["features"][10:12]
            result[k]=("pass",common+[r["gain"]/12,min(12,lane)/5,min(12,room)/5])
        else:
            z=lanes[k]
            result[k]=("turn",common+[z["gain"]/5,min(8,z["room"])/3])
    return result


@lru_cache(maxsize=1)
def reference():
    return read(OUT/"public-reference.json")


def evidence(e,info,seed,examples):
    prefix,choices=e["menu"].split(e["usual"]+"=",1)
    labels=(e["usual"]+"="+choices).split(" | ")
    statements=[]
    for k,(action,x) in info.items():
        # Take at most one example per other match for this specific alternative.
        nearest={}
        for r in examples:
            if r["seed"]==seed or r["action"]!=action:
                continue
            gap=dist(x,r["x"])
            if r["seed"] not in nearest or gap<nearest[r["seed"]][0]:
                nearest[r["seed"]]=(gap,r)
        games=[r for _,r in sorted(nearest.values(),key=lambda z:(z[0],z[1]["seed"]))[:10]]
        if len(games)<5:
            continue
        def total(side,metric):
            return sum(r[side][metric] for r in games)
        values=[]
        for metric,name in (("loss","turnovers"),("advance","5 m advances"),("goals_for","goals for"),
                            ("goals_against","goals against")):
            values.append(f'{name} {total("usual",metric)} vs {total("alternative",metric)}')
        statements.append(f'Across {len(games)} similar matches, usual movement versus {action} gave '+", ".join(values)+".")
    if not statements:
        return
    return prefix+" ".join(statements)+" "+" | ".join(labels)


def reconsider(game,t,usual,choose):
    key=speed(game,t,usual,choose)
    s=game["decisions"][t]["state"]
    if key not in (*UNIT,"5") or s["possession"]!=[0,s["active"]]:
        return key
    states=[r["state"] for r in game["decisions"][max(0,t-35):t+1]]
    e=options(states,len(states)-1,key)
    if not e:
        return key
    e["usual"]=key
    menu=evidence(e,features(e,s),game["seed"],reference())
    if not menu:
        return key
    picked=choose(pair(SYSTEM,menu))
    if picked not in e["buttons"]:
        raise ValueError("Unknown receiving choice")
    game.setdefault("matched_receiving_choices",[]).append(dict(tick=t,original=key,key=picked))
    return picked
