"""Build a crossing move with a pass from the middle to an open winger and a runner inside."""
from math import dist

from onside_passing import margin
from passing_targets import held_key,receiver_on_heading,receivers
from phase_controls import options,keys_for
from possession_routes import SYSTEM as POSSESSION_SYSTEM, fresh_touch,read as possession_read,rival_positions
from sampling_protocol import MENU_SUFFIX, displayed_keys
from tactical_context import direction,lane_gap

M=54.4
CROSS_SYSTEM=POSSESSION_SYSTEM+MENU_SUFFIX
SYSTEM=("We attack right. Look for an open winger who can receive and cross to a central runner. "
        "Keep a clear shot or a safer route if the pass to the wing is risky. A direction aims the pass. "
        "p plays a short ground pass, l a long ground pass, h a lofted cross. Choose one listed button.")

def outlet(s,previous):
    n=s["active"]
    if (not n or s["mode"]!="normal" or s["possession"]!=[0,n] or not .14<s["ball"][0]<.72
            or abs(s["ball"][1])*83.6>17):
        return None
    x,y,targets=receivers(s,previous)
    worlds=rival_positions(s)
    candidates=[]
    for j,rx,ry in targets:
        if (not j or margin(s,j)>-.55 or not .45<rx<.94 or not 16<abs(ry)*M<31 or
                (abs(ry)-abs(y))*M<7 or (rx-x)*M < -3):
            continue
        end=rx,ry
        length=dist((x,y),end)*M
        kick="p" if length<19 else "l"
        aim=direction(end,(x,y))
        if length>32 or aim=="5" or receiver_on_heading(x,y,targets,aim,.16 if kick=="p" else .38)[0]!=j:
            continue
        space=min(dist(end,r)*M for world in worlds for r in world)
        lane=min(lane_gap((x,y),end,world)*M for world in worlds)
        if space<4 or lane<2.15:continue
        support=[(tx-abs(ty)*.25+.10*(s["ours_roles"][t]==9),t) for t,tx,ty in targets
                 if t not in (0,j) and tx>.47 and abs(ty)*M<15 and margin(s,t)<.6]
        if support:
            value=min(space,10)+min(lane,7)+3*rx-.08*length
            candidates.append((value,j,aim,kick,max(support)[1]))
    if candidates:
        return max(candidates)[1:]

def read(game,i):
    from player_context import messages_at
    fs=game["features"].copy()
    cfg=fs.pop("wing_service")
    cross=dict(fs,possession_routes=dict(mode="cross",system=CROSS_SYSTEM))
    current=possession_read(dict(game,features=cross),i)
    if current:return current
    rows=game["decisions"]
    s=rows[i]["state"]
    if not s["active"] or s["possession"]!=[0,s["active"]] or s["mode"]!="normal" or not fresh_touch(rows,i):return None
    dest=outlet(s,rows[i-1]["state"] if i else None)
    if dest is None:return None
    winger,aim,kick,runner=dest
    old=messages_at(dict(game,features=fs),i)[-1]["content"]
    controls=keys_for(*options(fs))
    keys=displayed_keys(old,controls)
    if not keys:return None
    usual=old.split("preference is ",1)[1][0] if "preference is " in old else next(iter(keys))
    if usual=="s" and s["ball"][0]>.42:return None
    labels={k:controls[k].replace("_"," ") if k!="5" else "continue with current controls" for k in keys}
    if held_key(s)==aim:
        key=kick
        labels[key]=("short" if key=="p" else "long")+" pass out to the open winger"
        tag="wide_pass"
    else:
        key=aim
        labels[key]="turn toward the open winger for a pass"
        tag="aim_wide"
    text=(f"Open winger #{winger} can receive through a clear lane. #{runner} is in the middle for the next ball. "
          +" | ".join(f"{k}={v}" for k,v in sorted(labels.items())))
    return text,usual,tuple(labels),{key:tag}

def briefing(game,i):
    cue=read(game,i)
    return cue[:3] if cue else None

def messages(game,i):
    cue=read(game,i)
    if cue:
        supplying=any(tag in ("wide_pass","aim_wide") for tag in cue[3].values())
        system=game["features"]["wing_service"]["system"] if supplying else CROSS_SYSTEM
        return [dict(role="system",content=system),dict(role="user",content=cue[0])]
