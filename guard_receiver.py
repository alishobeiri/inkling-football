"""Read the leading receiver before the opposition releases a pass into our half."""
from math import dist, hypot

from tactical_context import direction, lane_gap, xy

METRES = 54.4
GUIDE = ("You control @, one defender. Compare defending the carrier, guarding the passing lane to a runner "
         "and holding shape. We defend the left goal. You can directly mark one runner at a time. Choose one "
         "displayed native button from the current positions.")


def situation(s, shirt=9):
    side, carrier = s["possession"]
    n = s["active"]
    if s["mode"] != "normal" or side != 1 or carrier in (0, shirt) or not n or not s["theirs_active"][shirt]:
        return None
    ball = xy(s["ball"])
    runner = xy(s["theirs"][shirt])
    if ball[0]>.20 or runner[0]>-.17 or abs(runner[1])*METRES>22:
        return None
    gap = dist(ball,runner)*METRES
    if not 4<gap<38 or (runner[0]-ball[0])*METRES>4:
        return None
    me = xy(s["ours"][n])
    others = [xy(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j not in (0,n) and on]
    if not others:
        return None
    to_runner = dist(me,runner)*METRES
    to_ball = dist(me,ball)*METRES
    if to_runner>15 or to_ball<3 or min(dist(p,runner) for p in others)*METRES < to_runner-2:
        return None
    if min(dist(p,ball) for p in others)*METRES>to_ball-1:
        return None
    line = min(0,ball[0],sorted(p[0] for p,on in zip(s["ours"],s["ours_active"]) if on)[1])
    if runner[0]<line-.025:
        return None
    u,v = xy(s["theirs_direction"][shirt])
    run = runner[0]+4*u, runner[1]+4*v
    width = hypot(run[0]+1,run[1])
    mark = run[0]-.035*(run[0]+1)/max(width,.01), run[1]-.035*run[1]/max(width,.01)
    length = max(.01,dist(ball,run))
    screen = run[0]+.047*(ball[0]-run[0])/length, run[1]+.047*(ball[1]-run[1])/length
    def button(target):
        return "x" if dist(me,target)*METRES<.85 else direction(target,me)
    return dict(mark=button(mark), screen=button(screen), runner=shirt, carrier=carrier,
                gap=round(to_runner,2), depth=round((runner[0]+1)*METRES,2))


def openings(rows, horizon):
    last=-horizon
    for i in range(len(rows)-horizon):
        if i-last<horizon:
            continue
        info=situation(rows[i]["state"])
        if info:
            yield i,info
            last=i


def ranked_targets(s,shirts):
    if s["mode"]!="normal" or s["possession"][0]!=1 or not s["active"]:
        return []
    ball=xy(s["ball"])
    cover=[xy(p) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if j!=s["active"] and on]
    result=[]
    for shirt in shirts:
        info=situation(s,shirt)
        if info is None:
            continue
        runner=xy(s["theirs"][shirt])
        # A strict current offside check matters when choosing among several runners.
        line=min(0,ball[0],sorted(p[0] for p,on in zip(s["ours"],s["ours_active"]) if on)[1])
        if runner[0]<line:
            continue
        space=min(dist(runner,p)*METRES for p in cover)
        lane=min(8.,lane_gap(ball,runner,cover)*METRES)
        priority=(-dist(runner,(-1.,0.))*METRES + .8*min(12.,space) + .65*lane
                  - .35*dist(ball,runner)*METRES - .5*info["gap"])
        result.append(dict(info,priority=priority,other_cover=round(space,1),lane=round(lane,1)))
    return sorted(result,key=lambda r:(-r["priority"],r["runner"]))


def other_cover(s,target):
    """Describe current help and a different unguarded runner the proposed direction would leave."""
    from turnover_steps import VECTORS
    n=s["active"]
    ours={k:xy(p) for k,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if k and k!=n and on}
    runner=target["runner"]
    pos=xy(s["theirs"][runner])
    nearest,helper=min((dist(pos,p)*METRES,k) for k,p in ours.items())
    cover=f"our #{helper} already within 4 m" if nearest<=4 else "no other defender within 6 m" if nearest>6 else "nearby cover"
    if target["mark"] not in VECTORS:
        return cover
    here=xy(s["ours"][n])
    dx,dy=VECTORS[target["mark"]]
    step=here[0]+.08*dx,here[1]+.08*dy
    exposed=[]
    for k,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])):
        if not k or not on or k==runner:
            continue
        q=xy(p)
        current=dist(q,here)*METRES
        if current<=4.5 and min(dist(q,v) for v in ours.values())*METRES>=6 and (dist(q,step)*METRES-current)>=2.5:
            exposed.append((current,k))
    return cover+(f", could leave their #{min(exposed)[1]} free" if exposed else "")


def marking_menu(game,i):
    from phase_controls import keys_for,options
    from player_context import KEY_TO_ACTION,messages_at
    from sampling_protocol import BALANCED_SUFFIX,MENU_SUFFIX,displayed_keys
    rows=game["decisions"]
    s=rows[i]["state"]
    # Reassess just after a new passer takes possession or control changes to a new defender.
    if i>=4 and all(r["state"]["possession"]==s["possession"] and r["state"]["active"]==s["active"]
                    and r["state"]["mode"]==s["mode"] and r["state"]["score"]==s["score"] for r in rows[i-4:i]):
        return None
    targets=ranked_targets(s,range(1,11))
    if not targets:
        return None
    fs=game["features"].copy()
    cfg=fs.pop("marking_menu")
    mode=cfg["mode"]
    ordinary=messages_at(dict(game,features=fs),i)
    controls=keys_for(*options(fs))
    system=ordinary[0]["content"]
    if not system.endswith((MENU_SUFFIX,BALANCED_SUFFIX)):
        system+=MENU_SUFFIX
    prompt=ordinary[1]["content"]
    keys=displayed_keys(prompt,controls)
    selected={}
    for option in targets:
        n=option["runner"]
        key=option["mark"]
        if mode in ("menu_only","neutral_usual") or mode in ("nine","neutral_nine") and n!=9 or mode=="three" and n not in (7,8,9):
            continue
        if key in selected:
            continue
        selected[key]=option
        if len(selected)==2:
            break
    if mode in ("neutral","neutral_usual","neutral_nine","matchups","coverage"):
        order=list(dict.fromkeys((*keys,*selected)))
        # Both variants counterbalance positional bias with exactly the same ordering.
        if (s["steps_left"]+s["active"])%2:
            order.reverse()
        choices=[]
        for key in order:
            name=controls[key].replace("_"," ")
            if key in selected and mode in ("matchups","coverage"):
                f=selected[key]
                reach="nearby" if f["gap"]<=6.5 else "farther away"
                lane="open lane" if f["lane"]>=2.5 else "covered lane"
                name+=f" to mark their #{f['runner']} goal-side ({reach}, {lane})"
                if mode=="coverage":
                    name+=", "+other_cover(s,f)
            choices.append(f"{key}={name}")
        lead=(f"Their #{s['possession'][1]} has the ball. A teammate is closer to the passer. "
              if mode in ("matchups","coverage") else "They have the ball. ")
        prompt=lead+" | ".join(choices)
        offered=displayed_keys(prompt,controls)
        assert set(offered)==(set(keys)|set(selected))
        return [dict(role="system",content=cfg["system"]),dict(role="user",content=prompt)],offered,dict(targets={k:f["runner"] for k,f in selected.items()})
    for key,f in selected.items():
        action=KEY_TO_ACTION[key].replace("_"," ")
        label=f"mark their #{f['runner']} goal-side"
        if key in keys:
            prompt+=f" The {key} option would {label}."
        else:
            prompt+=f" | {key}={action} to {label}"
        prompt+=(" Their passing lane is open." if f["lane"]>=3 else " The lane is narrow.")
    if selected:
        prompt="A teammate is closer to the passer. "+prompt
    offered=displayed_keys(prompt,controls)
    assert set(keys)<=set(offered)
    return [dict(role="system",content=system),dict(role="user",content=prompt)],offered,dict(targets={k:f["runner"] for k,f in selected.items()})


def messages(game,i):
    cue=marking_menu(game,i)
    return cue[0] if cue else None
